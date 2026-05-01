"""
app/tab_detect.py
- Hardcoded for fine-tuned YOLOv11n: Rocks / Rovers / Tracks
- Dropdown auto-selects fine-tuned model if found, shows beautiful name
- Legend always shows correct 3 classes — never falls back to old COCO classes
"""
import os, sys, time
import numpy as np
import streamlit as st
from PIL import Image
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import YOLO as YOLO_CFG


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_weights_path(path):
    if not path:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(_PROJECT_ROOT, path)


def _get_yolo_weights():
    # Resolve model from config first, then default project best.pt.
    candidates = [
        _resolve_weights_path(YOLO_CFG.get('model')),
        os.path.join(_PROJECT_ROOT, 'best.pt'),
    ]

    found = []
    for path in candidates:
        if path and os.path.isfile(path) and path not in found:
            found.append(path)
    return found


def _pretty_name(path):
    return '🔴 YOLOv11n — Fine-Tuned on Mars Terrain (Rocks · Rovers · Tracks)'


def _pil_to_bgr(pil):
    return cv2.cvtColor(np.array(pil.convert('RGB')), cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# ── Fixed legend for your trained model ──────────────────────────────────────
# Rocks  = HAZARD  (rover must go around)
# Rovers = SAFE    (self-detection, ignore for navigation)
# Tracks = SAFE    (previously driven ground = confirmed navigable)
FINETUNED_LEGEND = {
    'rocks' : {'dot': '#dd2222', 'hazard': True,  'label': 'Rocks',
               'desc': 'Rock obstacle — rover must avoid'},
    'rovers': {'dot': '#cc22cc', 'hazard': False, 'label': 'Rovers',
               'desc': 'Rover self-detection — safe to ignore'},
    'tracks': {'dot': '#ccaa00', 'hazard': False, 'label': 'Tracks',
               'desc': 'Wheel tracks — confirmed safe ground'},
}

DOT_COLORS = {
    'rocks'  : '#dd2222',
    'rovers' : '#cc22cc',
    'tracks' : '#ccaa00',
    'rock'   : '#dd2222',
    'sand'   : '#22cc55',
    'bedrock': '#cc9900',
    'slope'  : '#ff8800',
}

DESCRIPTIONS = {
    'rocks'  : 'Rock obstacle — rover must avoid',
    'rovers' : 'Rover self-detection — safe to ignore',
    'tracks' : 'Wheel tracks — confirmed safe ground',
    'rock'   : 'Rock obstacle — rover must avoid',
    'sand'   : 'Sandy ground — safe to drive',
    'bedrock': 'Flat bedrock — safe to drive',
    'slope'  : 'Steep slope — hazardous',
}


def render_detect():
    col_ctrl, col_main = st.columns([1, 3], gap="large")

    with col_ctrl:
        st.markdown('<div class="panel"><div class="panel-title">◈ Detector Config</div>',
                    unsafe_allow_html=True)

        # ── Weights dropdown — fine-tuned first, COCO as fallback ──
        yolo_files = _get_yolo_weights()

        if yolo_files:
            w_opts      = [_pretty_name(f) for f in yolo_files] + \
                          ['⚪ Baseline — COCO Pretrained (not Mars-specific)']
            default_idx = 0   # auto-select fine-tuned model
        else:
            w_opts      = ['⚪ Baseline — COCO Pretrained (not Mars-specific)']
            default_idx = 0

        sel_w = st.selectbox("YOLO Weights", w_opts, index=default_idx)

        if sel_w.startswith('⚪') or not yolo_files:
            weights_path = None
        else:
            sel_idx      = w_opts.index(sel_w)
            weights_path = yolo_files[sel_idx] if sel_idx < len(yolo_files) else None

        conf    = st.slider("Confidence Threshold", 0.10, 0.90,
                             float(YOLO_CFG['conf_threshold']), 0.05)
        # Clear stale result if confidence threshold changed
        if st.session_state.get('_detect_conf') != conf:
            st.session_state.pop('detect_result', None)
            st.session_state['_detect_conf'] = conf
        use_hm  = st.checkbox("Hazard Heatmap Overlay", value=True)
        use_lbl = st.checkbox("Show Detection Labels",  value=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Class Legend — always correct for your model ──────────
        st.markdown('<div class="panel"><div class="panel-title">◈ Class Legend</div>',
                    unsafe_allow_html=True)

        # Use live legend after detection; before detection use fixed correct legend
        if 'class_legend' in st.session_state and st.session_state['class_legend']:
            display_legend = st.session_state['class_legend']
        else:
            display_legend = FINETUNED_LEGEND

        for cls_name, meta in display_legend.items():
            if isinstance(meta, dict):
                is_haz = meta.get('hazard', False)
                dot    = meta.get('dot', DOT_COLORS.get(cls_name, '#888888'))
                desc   = meta.get('desc', DESCRIPTIONS.get(cls_name, ''))
                label  = meta.get('label', cls_name.title())
            else:
                is_haz = bool(meta)
                dot    = DOT_COLORS.get(cls_name, '#888888')
                desc   = DESCRIPTIONS.get(cls_name, '')
                label  = cls_name.title()

            hcol = '#ff4400' if is_haz else '#00cc55'
            htxt = '⚠ HAZARD — rover must avoid' if is_haz else '✓ SAFE — navigable'
            st.markdown(
                f'<div style="display:flex;align-items:flex-start;gap:10px;'
                f'margin:8px 0;padding:7px 0;border-bottom:1px solid #0e1c24;">'
                f'<div style="width:12px;height:12px;border-radius:50%;'
                f'background:{dot};flex-shrink:0;margin-top:3px;'
                f'box-shadow:0 0 7px {dot}99;"></div>'
                f'<div>'
                f'<div style="font-family:Rajdhani,sans-serif;font-size:1.05rem;'
                f'font-weight:700;color:#c0d8e0;">{label}</div>'
                f'<div style="font-family:\'Share Tech Mono\',monospace;'
                f'font-size:0.63rem;color:{hcol};margin:2px 0;">{htxt}</div>'
                f'<div style="font-family:\'Share Tech Mono\',monospace;'
                f'font-size:0.60rem;color:#2a5570;">{desc}</div>'
                f'</div></div>',
                unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Model Info ─────────────────────────────────────────────
        if weights_path:
            model_name  = 'YOLOv11n — Mars Fine-Tuned'
            map_val     = 'mAP50: 85.1%'
            classes_val = 'Rocks · Rovers · Tracks'
            status_col  = '#00cc55'
            status_txt  = '✓ TRAINED ON 2564 MARS IMAGES'
        else:
            model_name  = 'YOLOv11n — COCO Pretrained'
            map_val     = 'Not Mars-specific'
            classes_val = '80 generic COCO classes'
            status_col  = '#ffaa00'
            status_txt  = '⚠ LOAD FINE-TUNED WEIGHTS ABOVE'

        st.markdown(
            f'<div class="panel"><div class="panel-title">◈ Model Info</div>'
            f'<div class="panel-body">'
            f'Model &nbsp;&nbsp;&nbsp;&nbsp; {model_name}<br>'
            f'Classes &nbsp;&nbsp;&nbsp; {classes_val}<br>'
            f'Accuracy &nbsp;&nbsp; {map_val}<br>'
            f'Speed &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.3ms @ 640px<br>'
            f'Dataset &nbsp;&nbsp;&nbsp; SRL · 2564 images<br><br>'
            f'<span style="color:{status_col};font-size:0.68rem;'
            f'letter-spacing:0.10em;">{status_txt}</span>'
            f'</div></div>',
            unsafe_allow_html=True)

    # ── Main detection area ───────────────────────────────────────────────
    with col_main:
        uploaded = st.file_uploader(
            "Upload Mars terrain image",
            type=['jpg', 'jpeg', 'png'],
            label_visibility='collapsed',
            key='detect_uploader',
        )

        has_translated = 'translated_pil' in st.session_state
        if not uploaded:
            if has_translated:
                st.markdown(
                    '<div style="font-family:\'Share Tech Mono\',monospace;'
                    'font-size:0.78rem;color:#00cc55;margin:6px 0 4px;">'
                    '✓ Translated image available from Translate tab</div>',
                    unsafe_allow_html=True)
                if st.button("◈  USE TRANSLATED IMAGE", key="btn_use_translated"):
                    # Only clear results if source is actually changing
                    if st.session_state.get('_detect_source_type') != 'translated':
                        st.session_state.pop('detect_result', None)
                        st.session_state.pop('_detect_file_id', None)
                        st.session_state['_detect_source_type'] = 'translated'
                    st.session_state['detect_source'] = st.session_state['translated_pil']
            else:
                st.markdown(
                    '<div style="font-family:\'Share Tech Mono\',monospace;'
                    'font-size:0.76rem;color:#2a5060;margin:6px 0 4px;">'
                    '◈ Run TRANSLATE tab first to use CycleGAN output here</div>',
                    unsafe_allow_html=True)

        input_pil = None
        if uploaded:
            # Track file identity — clear ALL stale results when a NEW image is uploaded
            file_id = f"{uploaded.name}_{uploaded.size}"
            if st.session_state.get('_detect_file_id') != file_id:
                st.session_state.pop('detect_result', None)
                st.session_state.pop('detect_source', None)
                st.session_state.pop('nav_detections', None)
                st.session_state.pop('nav_image_bgr', None)
                st.session_state['_detect_file_id'] = file_id
                st.session_state['_detect_source_type'] = 'upload'
            input_pil = Image.open(uploaded).convert('RGB')
            st.session_state['detect_source'] = input_pil
        elif 'detect_source' in st.session_state:
            input_pil = st.session_state['detect_source']

        if input_pil:
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            run = st.button("◈  RUN DETECTION", key="btn_detect",
                            use_container_width=True)

            if run:
                with st.spinner("Loading YOLOv11n Mars fine-tuned model..."):
                    try:
                        from models.yolo_wrapper import MarsYOLO, _HAZARD_CLASSES
                        det      = MarsYOLO(weights_path=weights_path)
                        det.conf = conf

                        # Build live legend from actual loaded model class names
                        live = {}
                        for cid, cname in det.class_names.items():
                            cn = cname.lower()
                            live[cn] = {
                                'dot'   : DOT_COLORS.get(cn, '#888888'),
                                'hazard': cn in _HAZARD_CLASSES,
                                'label' : cname.title(),
                                'desc'  : DESCRIPTIONS.get(cn, ''),
                            }
                        st.session_state['class_legend'] = live
                        err = None
                    except Exception as e:
                        err = str(e)

                if err:
                    st.error(f"YOLO load failed: {err}")
                else:
                    img_bgr = _pil_to_bgr(input_pil)
                    with st.spinner("Detecting Mars terrain features..."):
                        t0   = time.time()
                        dets = det.detect(img_bgr)
                        ms   = (time.time() - t0) * 1000

                    ann = det.draw(img_bgr, dets) if use_lbl else img_bgr.copy()
                    if use_hm:
                        from navigation.hazard_map import HazardMap
                        hm   = HazardMap()
                        grid = hm.build(dets, image_size=img_bgr.shape[:2],
                                        image_bgr=img_bgr)
                        hm_c = hm.colorise(grid, size=img_bgr.shape[:2])
                        ann  = cv2.addWeighted(ann, 0.72, hm_c, 0.28, 0)

                    summ = det.summary(dets)
                    st.session_state['detect_result'] = {
                        'ann': ann, 'dets': dets, 'summ': summ, 'ms': ms,
                    }
                    st.session_state['nav_detections'] = dets
                    st.session_state['nav_image_bgr']  = img_bgr

            if 'detect_result' in st.session_state:
                res = st.session_state['detect_result']
                st.markdown("---")

                cl, cr = st.columns(2, gap="medium")
                with cl:
                    st.image(input_pil, use_container_width=True)
                    st.markdown('<div class="img-cap">Original Input</div>',
                                unsafe_allow_html=True)
                with cr:
                    st.image(_bgr_to_pil(res['ann']), use_container_width=True)
                    ol = "YOLOv11n Detections + Terrain Heatmap" if use_hm \
                         else "YOLOv11n Detections"
                    st.markdown(f'<div class="img-cap">{ol}</div>',
                                unsafe_allow_html=True)

                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                summ   = res['summ']
                m1, m2, m3, m4, m5 = st.columns(5)
                cards = [
                    (f"{res['ms']:.0f}ms", "Inference",   ""),
                    (str(summ['total']),    "Detections",  ""),
                    (f"{summ['hazard_pct']}%", "Hazard %",
                     "kpi-safe" if summ['hazard_pct'] < 40 else "kpi-warn"),
                    ("✓ SAFE" if summ['safe_path'] else "✗ RISK",
                     "Path Status",
                     "kpi-safe" if summ['safe_path'] else "kpi-warn"),
                    (str(list(summ['by_class'].values())[0]
                         if summ['by_class'] else 0),
                     "Top Class Count", ""),
                ]
                for cm, (val, lbl, cls) in zip([m1, m2, m3, m4, m5], cards):
                    with cm:
                        st.markdown(
                            f'<div class="kpi {cls}">'
                            f'<div class="kpi-val">{val}</div>'
                            f'<div class="kpi-lbl">{lbl}</div></div>',
                            unsafe_allow_html=True)

                # ── Detection Log ──────────────────────────────────
                st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
                st.markdown('<div class="panel-title">◈ Detection Log</div>',
                            unsafe_allow_html=True)
                if res['dets']:
                    header = (
                        '<div style="background:#0a1014;border:1px solid #142030;'
                        'padding:14px 16px;border-radius:2px;">'
                        '<div style="display:grid;'
                        'grid-template-columns:1.2fr 0.8fr 0.8fr 1.4fr;'
                        'gap:8px;padding-bottom:8px;margin-bottom:6px;'
                        'border-bottom:1px solid #1a3040;">'
                        '<span style="font-family:Share Tech Mono,monospace;'
                        'font-size:0.74rem;color:#ff4400;letter-spacing:0.16em;">'
                        'CLASS</span>'
                        '<span style="font-family:Share Tech Mono,monospace;'
                        'font-size:0.74rem;color:#ff4400;letter-spacing:0.16em;">'
                        'CONF</span>'
                        '<span style="font-family:Share Tech Mono,monospace;'
                        'font-size:0.74rem;color:#ff4400;letter-spacing:0.16em;">'
                        'HAZARD</span>'
                        '<span style="font-family:Share Tech Mono,monospace;'
                        'font-size:0.74rem;color:#ff4400;letter-spacing:0.16em;">'
                        'BOX</span>'
                        '</div>'
                    )
                    rows = ""
                    for d in res['dets'][:15]:
                        hc = "#ff4400" if d['is_hazard'] else "#00cc55"
                        ht = "⚠ YES" if d['is_hazard'] else "✓ NO"
                        x1, y1, x2, y2 = d['box']
                        cc = "#ffe0d0" if d['is_hazard'] else "#d0ffe0"
                        rows += (
                            '<div style="display:grid;'
                            'grid-template-columns:1.2fr 0.8fr 0.8fr 1.4fr;'
                            'gap:8px;padding:6px 0;'
                            'border-bottom:1px solid #0e1c24;">'
                            f'<span style="font-family:Rajdhani,sans-serif;'
                            f'font-size:0.94rem;font-weight:700;color:{cc};">'
                            f'{d["class_name"].title()}</span>'
                            f'<span style="font-family:Share Tech Mono,monospace;'
                            f'font-size:0.80rem;color:#8ab8c8;">'
                            f'{d["confidence"]}</span>'
                            f'<span style="font-family:Share Tech Mono,monospace;'
                            f'font-size:0.76rem;color:{hc};font-weight:700;">'
                            f'{ht}</span>'
                            f'<span style="font-family:Share Tech Mono,monospace;'
                            f'font-size:0.70rem;color:#4a7888;">'
                            f'{x1},{y1}→{x2},{y2}</span>'
                            '</div>'
                        )
                    st.markdown(header + rows + '</div>', unsafe_allow_html=True)
                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                    if summ['safe_path']:
                        st.success("✓ Path assessment: NAVIGABLE — low rock density")
                    else:
                        st.warning("⚠ Path assessment: HIGH HAZARD — dense rock field")
                else:
                    st.info("No detections above confidence threshold.")

        else:
            st.markdown(
                '<div style="text-align:center;padding:80px 0;">'
                '<div style="font-size:3rem">◈</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.82rem;'
                'color:#1a3545;letter-spacing:0.2em;margin-top:14px;">'
                'UPLOAD A MARS TERRAIN IMAGE TO BEGIN DETECTION</div>'
                '</div>',
                unsafe_allow_html=True)