"""
models/yolo_wrapper.py
=======================
Supports three class schemas automatically:
  1. Pretrained COCO (no fine-tune) → coco_to_mars mapping
  2. SRL dataset: Rocks, Rovers, Tracks (3 classes)
  3. Mars-eoe70: Black Crater, Dune, Regolith, Rock (4-5 classes)
  4. Your custom 5-class: rock, sand, bedrock, slope, rover_part

Auto-detects by reading model.names after loading.
"""

import os, sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import importlib, torch
    _cfg        = importlib.import_module('config')
    _yolo_dict  = getattr(_cfg, 'YOLO', {})
    _DEVICE     = getattr(_cfg, 'DEVICE', 'cpu')
    _CONF       = _yolo_dict.get('conf_threshold', 0.25)
    _IOU        = _yolo_dict.get('iou_threshold',  0.45)
    _IMGSZ      = _yolo_dict.get('image_size',     640)
    _MODEL_NAME = _yolo_dict.get('model',          r'best.pt')
except Exception as e:
    _DEVICE     = 'cpu'
    _CONF       = 0.25
    _IOU        = 0.45
    _IMGSZ      = 640
    _MODEL_NAME = r'v2\mars_cyclegan_v2\best.pt'

# BGR colours for display
_CLASS_COLORS = {
    'rock'       : (0,  0,  220),
    'rocks'      : (0,  0,  220),
    'sand'       : (0,  200, 80),
    'bedrock'    : (0,  130, 180),
    'slope'      : (0,  165, 255),
    'rover_part' : (220,0,  220),
    'rovers'     : (220,0,  220),
    'tracks'     : (180,180,0),
    'black crater': (0, 0, 160),
    'crater'     : (0, 0, 160),
    'dune'       : (0, 200, 80),
    'regolith'   : (0, 130, 80),
    'regolith rock': (0,0, 220),
    'default'    : (128,128,128),
}

# Which classes are hazardous (rover must avoid)
_HAZARD_CLASSES = {
    'rock', 'rocks', 'slope', 'black crater', 'crater', 'regolith rock'
}

# COCO id → Mars class name (fallback when using pretrained weights)
_COCO_TO_MARS = {
    0:'rover_part', 1:'slope', 2:'rock', 56:'bedrock',
    57:'sand', 60:'bedrock', 62:'rock',
}


class MarsYOLO:
    def __init__(self, weights_path=None, device=None):
        try:
            from ultralytics import YOLO as _UY
        except ImportError:
            raise ImportError("pip install ultralytics")

        self.device = device or _DEVICE
        self.conf   = _CONF
        self.iou    = _IOU
        self.imgsz  = _IMGSZ

        if weights_path and os.path.isfile(weights_path):
            self._model = _UY(weights_path)
            self.mode   = 'finetuned'
        else:
            self._model = _UY(_MODEL_NAME)
            self.mode   = 'pretrained'

        # Auto-detect class schema from model
        self.class_names = self._read_model_names()
        print(f"[MarsYOLO] mode={self.mode} classes={list(self.class_names.values())}")

    def _read_model_names(self) -> dict:
        """Read names from model, normalise to lowercase."""
        try:
            raw = self._model.names   # {0:'Rock', 1:'Rover', ...}
            return {k: v.lower() for k, v in raw.items()}
        except Exception:
            return {0:'rock', 1:'sand', 2:'bedrock', 3:'slope', 4:'rover_part'}

    def detect(self, image) -> list:
        results = self._model.predict(
            image, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )
        out = []
        for r in results:
            if r.boxes is None: continue
            h, w = r.orig_shape
            for box in r.boxes:
                raw_cid = int(box.cls.item())
                conf    = float(box.conf.item())
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy().tolist()

                if self.mode == 'pretrained':
                    cls_name = _COCO_TO_MARS.get(raw_cid, 'rock')
                else:
                    cls_name = self.class_names.get(raw_cid, 'rock')

                is_hazard = cls_name in _HAZARD_CLASSES
                out.append({
                    'class_id'  : raw_cid,
                    'class_name': cls_name,
                    'confidence': round(conf, 3),
                    'box'       : [int(x1),int(y1),int(x2),int(y2)],
                    'box_norm'  : [x1/w, y1/h, x2/w, y2/h],
                    'is_hazard' : is_hazard,
                })
        return out

    def draw(self, image: np.ndarray, detections: list, alpha=0.35):
        img = image.copy(); overlay = img.copy()
        for d in detections:
            x1,y1,x2,y2 = d['box']
            color = _CLASS_COLORS.get(d['class_name'],
                    _CLASS_COLORS['default'])
            cv2.rectangle(overlay,(x1,y1),(x2,y2),color,-1)
            cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
            lbl = f"{d['class_name']} {d['confidence']:.2f}"
            lw,lh = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)[0]
            cv2.rectangle(img,(x1,y1-lh-6),(x1+lw+4,y1),color,-1)
            cv2.putText(img,lbl,(x1+2,y1-3),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1,cv2.LINE_AA)
        cv2.addWeighted(overlay,alpha,img,1-alpha,0,img)
        return img

    def summary(self, detections):
        counts = {}
        hz     = 0
        for d in detections:
            counts[d['class_name']] = counts.get(d['class_name'],0) + 1
            if d['is_hazard']: hz += 1
        total  = len(detections)
        hpct   = hz/total*100 if total else 0
        return {'total':total, 'by_class':counts,
                'hazard_pct':round(hpct,1), 'safe_path':hpct<50}

    def get_display_classes(self) -> dict:
        """Return {class_name: {color, hazard}} for UI legend."""
        result = {}
        for cid, name in self.class_names.items():
            result[name] = {
                'color'  : '#{:02x}{:02x}{:02x}'.format(
                    *reversed(_CLASS_COLORS.get(name, _CLASS_COLORS['default']))),
                'hazard' : name in _HAZARD_CLASSES,
            }
        return result