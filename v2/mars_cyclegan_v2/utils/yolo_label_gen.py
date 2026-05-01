"""
utils/yolo_label_gen.py
========================
Automatically generate YOLO training labels from Mars images.
NO manual annotation needed.

Strategy:
    We use classical CV (edge detection + brightness analysis) to
    classify image regions into Mars terrain classes, then output
    YOLO-format .txt label files.

    This is called "pseudo-labelling" — good enough to fine-tune
    YOLOv11n, which already has strong COCO priors.

Pipeline:
    1. Load image (ideally a CycleGAN-translated image from trainB)
    2. Run Canny edge detector → find rock edges
    3. Analyse brightness → classify sand vs bedrock
    4. Output YOLO .txt label file (one line per detection box)

YOLO label format (per line):
    class_id  cx  cy  w  h   (all normalised 0–1)

Classes:
    0 = rock       (high edges, medium brightness)
    1 = sand       (low edges, high brightness)
    2 = bedrock    (medium edges, low-medium brightness)
    3 = slope      (gradient analysis)
    4 = rover_part (not auto-labelled — too complex)

Usage:
    python utils/yolo_label_gen.py --input data/trainB --output data/yolo_labels
    python utils/yolo_label_gen.py --input data/trainB --output data/yolo_labels --vis
"""

import os
import sys
import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import YOLO as YOLO_CFG


# ══════════════════════════════════════════════════════════════
# LABEL GENERATOR
# ══════════════════════════════════════════════════════════════

class MarsLabelGenerator:
    """
    Classical CV pipeline to auto-label Mars terrain images.

    Works best on:
    - CycleGAN-translated images (realistic texture)
    - Raw NASA AI4Mars images

    Produces YOLO .txt files ready for ultralytics training.
    """

    def __init__(self,
                 edge_thresh     = YOLO_CFG['rock_edge_threshold'],
                 rock_min_area   = YOLO_CFG['rock_min_area'],
                 rock_max_area   = YOLO_CFG['rock_max_area'],
                 sand_brightness = YOLO_CFG['sand_brightness_min'],
                 ):
        self.edge_thresh     = edge_thresh
        self.rock_min_area   = rock_min_area
        self.rock_max_area   = rock_max_area
        self.sand_brightness = sand_brightness

    # ── Main labelling entry point ────────────────────────────

    def label_image(self, img_bgr: np.ndarray) -> list:
        """
        Analyse one BGR image and return YOLO annotations.

        Returns:
            List of (class_id, cx, cy, w, h)  — all normalised [0,1]
        """
        H, W = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        annotations = []

        # Step 1 — detect rocks via edge contours
        rock_boxes = self._detect_rocks(gray, H, W)
        annotations.extend([(0, *box) for box in rock_boxes])

        # Step 2 — detect sand regions
        sand_boxes = self._detect_sand(gray, H, W)
        annotations.extend([(1, *box) for box in sand_boxes])

        # Step 3 — detect bedrock (medium brightness, medium edge)
        bedrock_boxes = self._detect_bedrock(gray, H, W)
        annotations.extend([(2, *box) for box in bedrock_boxes])

        # Step 4 — detect slopes via gradient
        slope_boxes = self._detect_slopes(gray, H, W)
        annotations.extend([(3, *box) for box in slope_boxes])

        # Remove overlapping boxes (simple NMS)
        annotations = self._soft_nms(annotations)

        return annotations

    # ── Rock detection ────────────────────────────────────────

    def _detect_rocks(self, gray: np.ndarray, H: int, W: int) -> list:
        """
        Rocks = high edge density blobs.
        Uses Canny + contour detection.
        """
        # Enhance contrast first
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        edges = cv2.Canny(enhanced,
                          self.edge_thresh,
                          self.edge_thresh * 2)

        # Dilate to connect nearby edges into blobs
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(dilated,
                                        cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.rock_min_area <= area <= self.rock_max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                # Normalise to [0,1]
                cx = (x + w / 2) / W
                cy = (y + h / 2) / H
                nw = w / W
                nh = h / H
                boxes.append((cx, cy, nw, nh))
        return boxes

    # ── Sand detection ────────────────────────────────────────

    def _detect_sand(self, gray: np.ndarray, H: int, W: int) -> list:
        """
        Sand = large bright, low-texture regions.
        Segments into grid cells and checks each cell.
        """
        boxes = []
        grid  = 4   # divide image into 4x4 grid
        cell_h = H // grid
        cell_w = W // grid

        for row in range(grid):
            for col in range(grid):
                y1 = row * cell_h;  y2 = y1 + cell_h
                x1 = col * cell_w;  x2 = x1 + cell_w
                cell  = gray[y1:y2, x1:x2]

                brightness = cell.mean()
                edge_score = cv2.Laplacian(cell, cv2.CV_64F).var()

                # Sand: bright + low edges
                if brightness > self.sand_brightness and edge_score < 200:
                    cx = (x1 + cell_w / 2) / W
                    cy = (y1 + cell_h / 2) / H
                    nw = cell_w / W
                    nh = cell_h / H
                    boxes.append((cx, cy, nw, nh))
        return boxes

    # ── Bedrock detection ─────────────────────────────────────

    def _detect_bedrock(self, gray: np.ndarray, H: int, W: int) -> list:
        """
        Bedrock = medium brightness, medium texture, large flat areas.
        """
        boxes  = []
        grid   = 4
        cell_h = H // grid
        cell_w = W // grid

        for row in range(grid):
            for col in range(grid):
                y1 = row * cell_h;  y2 = y1 + cell_h
                x1 = col * cell_w;  x2 = x1 + cell_w
                cell = gray[y1:y2, x1:x2]

                brightness = cell.mean()
                edge_score = cv2.Laplacian(cell, cv2.CV_64F).var()

                # Bedrock: medium brightness, medium edges
                if (80 < brightness < self.sand_brightness and
                        200 <= edge_score < 800):
                    cx = (x1 + cell_w / 2) / W
                    cy = (y1 + cell_h / 2) / H
                    nw = cell_w / W
                    nh = cell_h / H
                    boxes.append((cx, cy, nw, nh))
        return boxes

    # ── Slope detection ───────────────────────────────────────

    def _detect_slopes(self, gray: np.ndarray, H: int, W: int) -> list:
        """
        Slopes = strong vertical brightness gradient in a region.
        Uses Sobel Y to find regions with consistent top-dark / bottom-bright.
        """
        sobelY = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        sobelY = np.abs(sobelY)

        # Find large smooth gradient regions (not edges, but gradients)
        blurred = cv2.GaussianBlur(sobelY.astype(np.float32), (21, 21), 0)
        _, mask  = cv2.threshold(blurred, blurred.mean() * 1.8, 255,
                                 cv2.THRESH_BINARY)
        mask = mask.astype(np.uint8)

        kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
        cleaned  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1500:   # slopes must be reasonably large
                x, y, w, h = cv2.boundingRect(cnt)
                boxes.append(((x + w/2)/W, (y + h/2)/H, w/W, h/H))
        return boxes

    # ── Soft NMS — remove near-duplicate boxes ────────────────

    def _soft_nms(self, annotations: list, iou_thresh: float = 0.5) -> list:
        """
        Remove overlapping boxes from the same or different classes.
        Keeps the box that was added first (deterministic).
        """
        if len(annotations) < 2:
            return annotations

        kept = []
        for ann in annotations:
            cls_id, cx, cy, w, h = ann
            overlap = False
            for k_cls, kcx, kcy, kw, kh in kept:
                # Approximate IoU via centre distance + size
                dist_x = abs(cx - kcx)
                dist_y = abs(cy - kcy)
                if dist_x < (w + kw) / 2 * 0.7 and dist_y < (h + kh) / 2 * 0.7:
                    overlap = True
                    break
            if not overlap:
                kept.append(ann)
        return kept

    # ── Visualisation ─────────────────────────────────────────

    def visualise(self, img_bgr: np.ndarray,
                  annotations: list) -> np.ndarray:
        """Draw annotations on image for quality inspection."""
        img = img_bgr.copy()
        H, W = img.shape[:2]

        CLASS_COLORS = {
            0: (0,   0,   220),   # rock
            1: (0,   200, 80),    # sand
            2: (180, 130, 0),     # bedrock
            3: (0,   165, 255),   # slope
        }
        CLASS_NAMES = {0:'rock', 1:'sand', 2:'bedrock', 3:'slope'}

        for cls_id, cx, cy, nw, nh in annotations:
            x1 = int((cx - nw/2) * W)
            y1 = int((cy - nh/2) * H)
            x2 = int((cx + nw/2) * W)
            y2 = int((cy + nh/2) * H)
            color = CLASS_COLORS.get(cls_id, (128,128,128))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = CLASS_NAMES.get(cls_id, '?')
            cv2.putText(img, label, (x1+2, y1+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        color, 1, cv2.LINE_AA)
        return img


# ══════════════════════════════════════════════════════════════
# BATCH PROCESSOR
# ══════════════════════════════════════════════════════════════

def generate_labels(input_dir: str, output_dir: str,
                    visualise: bool = False) -> int:
    """
    Process all images in input_dir and write YOLO .txt files to output_dir.

    Returns:
        Number of images processed.
    """
    os.makedirs(output_dir, exist_ok=True)
    if visualise:
        vis_dir = output_dir + '_vis'
        os.makedirs(vis_dir, exist_ok=True)

    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
    files    = [f for f in os.listdir(input_dir)
                if os.path.splitext(f)[-1].lower() in IMG_EXTS]

    if not files:
        print(f"❌ No images found in: {input_dir}")
        return 0

    gen      = MarsLabelGenerator()
    n_labels = 0
    n_empty  = 0

    print(f"\n[LabelGen] Processing {len(files)} images...")
    print(f"           Input  : {input_dir}")
    print(f"           Output : {output_dir}")
    if visualise:
        print(f"           Vis    : {vis_dir}")
    print()

    for fname in tqdm(files, unit='img'):
        img_path = os.path.join(input_dir, fname)
        img_bgr  = cv2.imread(img_path)
        if img_bgr is None:
            continue

        annotations = gen.label_image(img_bgr)

        # Write YOLO label file
        stem    = os.path.splitext(fname)[0]
        lbl_path = os.path.join(output_dir, stem + '.txt')

        if annotations:
            with open(lbl_path, 'w') as f:
                for cls_id, cx, cy, w, h in annotations:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            n_labels += 1
        else:
            # Write empty file (YOLO needs it for background images)
            open(lbl_path, 'w').close()
            n_empty += 1

        # Save visualisation
        if visualise and annotations:
            vis = gen.visualise(img_bgr, annotations)
            cv2.imwrite(os.path.join(vis_dir, fname), vis)

    print(f"\n  ✅  Done!")
    print(f"     Labelled : {n_labels} images  ({n_labels/len(files)*100:.1f}%)")
    print(f"     Empty    : {n_empty}  images  (background / no detections)")
    print(f"     Labels   → {output_dir}")
    return n_labels


# ══════════════════════════════════════════════════════════════
# YOLO DATASET YAML WRITER
# ══════════════════════════════════════════════════════════════

def write_dataset_yaml(data_root: str, output_path: str = None) -> str:
    """
    Write a dataset.yaml file for ultralytics YOLO training.

    Args:
        data_root   : path to data/ folder (contains trainB/, testB/, yolo_labels/)
        output_path : where to save the yaml (default: data_root/mars.yaml)

    Returns:
        Path to the written yaml file.
    """
    if output_path is None:
        output_path = os.path.join(data_root, 'mars.yaml')

    from config import YOLO as YOLO_CFG
    classes = YOLO_CFG['classes']

    yaml_content = f"""# Mars Terrain YOLO Dataset
# Auto-generated by utils/yolo_label_gen.py

path: {os.path.abspath(data_root)}

train: trainB          # images
val:   testB           # images

# Labels are in yolo_labels/ — ultralytics finds them automatically
# by replacing 'images' with 'labels' in the path.
# Rename yolo_labels/ to labels/ for auto-discovery OR configure below.
label_path: yolo_labels

nc: {len(classes)}     # number of classes
names: {list(classes.values())}
"""

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"[LabelGen] Dataset YAML → {output_path}")
    return output_path


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Auto-generate YOLO labels for Mars terrain images'
    )
    parser.add_argument('--input',  type=str,
                        default='data/trainB',
                        help='Folder of input images')
    parser.add_argument('--output', type=str,
                        default='data/yolo_labels',
                        help='Folder to write YOLO .txt label files')
    parser.add_argument('--vis', action='store_true',
                        help='Also save visualisation images for quality check')
    parser.add_argument('--yaml', action='store_true',
                        help='Also write data/mars.yaml for training')
    args = parser.parse_args()

    generate_labels(args.input, args.output, visualise=args.vis)

    if args.yaml:
        write_dataset_yaml('data')