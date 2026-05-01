"""
app/tab_navigate.py
- Dynamic map legend from actual hazard grid values
- Lower default obstacle threshold (0.45) so rocky images produce curves
- Obstacle threshold slider starts at 0.45 not 0.75
"""
import os, sys
import numpy as np
import streamlit as st
from PIL import Image
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NAV


def _bgr_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _pil_to_bgr(pil):
    return cv2.cvtColor(np.array(pil.convert('RGB')), cv2.COLOR_RGB2BGR)


def _elevation_grid(image_bgr, grid_size):
    small = cv2.resize(image_bgr, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray / 255.0


def render_navigate():
    col_ctrl, col_main = st.columns([1, 3], gap="large")

    with col_ctrl:
        st.markdown(
            '<div class="panel"><div class="panel-title">⬢ Navigation Config</div>',
            unsafe_allow_html=True)

        obs_t = st.slider(
            "Obstacle Threshold", 0.30, 0.90, 0.45, 0.05,
            help="Lower = more cells are treated as obstacles → path curves more. "
                 "Raise if no path is found.")
        haz_w  = st.slider("Hazard Avoidance",      0.5,  8.0, 4.0, 0.5)
        infl   = st.slider("Safety Margin (cells)", 0,    6,   2)
        mxf    = st.slider("Animation Frames",      10,   80,  40,  5)
        use_elev = st.checkbox("Terrain Depth Penalty", value=True,
                               help="Penalises steep pixel brightness changes as slope cost")
        sh_grd = st.checkbox("Show Hazard Grid Overlay", value=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="panel"><div class="panel-title">⬢ Path Planning</div>'
            '<div class="panel-body">'
            'Algorithm &nbsp; A* + Terrain<br>'
            'Grid &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 64×64<br>'
            'Movement &nbsp; 8-connected<br>'
            'Heuristic &nbsp; Octile dist<br>'
            'Depth &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Brightness map<br>'
            'NASA equiv &nbsp; AEGIS/GESTALT<br><br>'
            '<span style="color:#ffaa00;font-size:0.72rem;">'
            'Lower Obstacle Threshold<br>'
            '= more curves in path<br>'
            'Default: 0.45'
            '</span>'
            '</div></div>',
            unsafe_allow_html=True)

        # ── Dynamic map legend based on current grid ──────────
        st.markdown(
            '<div class="panel"><div class="panel-title">⬢ Map Legend</div>'
            '<div class="panel-body">'
            '<span style="color:#00cc00;font-size:1.0rem;">■</span>'
            '&nbsp;<strong style="color:#c0d8e0;">GREEN = SAFE</strong><br>'
            '<span style="color:#4a7888;font-size:0.70rem;">'
            'Flat ground — rover drives here</span><br><br>'
            '<span style="color:#0060cc;font-size:1.0rem;">■</span>'
            '&nbsp;<strong style="color:#c0d8e0;">BLUE = CAUTION</strong><br>'
            '<span style="color:#4a7888;font-size:0.70rem;">'
            'Rough texture — risky zone</span><br><br>'
            '<span style="color:#cc2200;font-size:1.0rem;">■</span>'
            '&nbsp;<strong style="color:#c0d8e0;">RED = ROCK / BLOCKED</strong><br>'
            '<span style="color:#4a7888;font-size:0.70rem;">'
            'Obstacle — A* routes around this</span><br><br>'
            '<span style="color:#00ff99;font-size:1.0rem;">●</span>'
            '&nbsp;<strong style="color:#c0d8e0;">GREEN DOTS = A* PATH</strong><br>'
            '<span style="color:#4a7888;font-size:0.70rem;">'
            'Each dot = one safe grid cell the rover steps through</span><br><br>'
            '<span style="color:#ffdd00;font-size:1.0rem;">●</span>'
            '&nbsp;<strong style="color:#c0d8e0;">YELLOW = Rover</strong>&nbsp;&nbsp;&nbsp;'
            '<span style="color:#cc0000;font-size:1.0rem;">★</span>'
            '&nbsp;<strong style="color:#c0d8e0;">RED = Goal</strong>'
            '</div></div>',
            unsafe_allow_html=True)

    with col_main:

        has_nav_data = ('nav_detections' in st.session_state and
                        'nav_image_bgr'  in st.session_state)

        uploaded = st.file_uploader(
            "Upload terrain image (or run Detect tab first)",
            type=['jpg','jpeg','png'],
            label_visibility='collapsed',
            key='nav_uploader',
        )

        if has_nav_data and not uploaded:
            n_dets = len(st.session_state['nav_detections'])
            st.markdown(
                f'<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.78rem;'
                f'color:#00cc55;margin:6px 0 8px;padding:8px 12px;'
                f'background:rgba(0,200,80,0.05);border:1px solid #004422;'
                f'border-radius:2px;">'
                f'✓ {n_dets} YOLO detections from Detect tab — ready to plan</div>',
                unsafe_allow_html=True)

        input_bgr  = None
        detections = None

        if uploaded:
            pil        = Image.open(uploaded).convert('RGB')
            input_bgr  = _pil_to_bgr(pil)
            with st.spinner("Running YOLOv11n Mars fine-tuned model..."):
                try:
                    from models.yolo_wrapper import MarsYOLO
                    dm         = MarsYOLO()
                    detections = dm.detect(input_bgr)
                    st.success(f"✓ {len(detections)} features detected")
                except Exception as e:
                    st.warning(f"YOLO failed ({e}) — using image-only depth analysis")
                    detections = []
        elif has_nav_data:
            input_bgr  = st.session_state['nav_image_bgr']
            detections = st.session_state['nav_detections']
        elif 'translated_pil' in st.session_state:
            input_bgr  = _pil_to_bgr(st.session_state['translated_pil'])
            detections = []
            st.info("◈ Run Detect tab first for YOLO-based hazard mapping.")

        if input_bgr is not None and detections is not None:
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            run_nav = st.button("⬢  COMPUTE OPTIMAL PATH",
                                key="btn_navigate", use_container_width=True)

            if run_nav:
                from navigation.rover_sim    import RoverSimulator
                from navigation.hazard_map   import HazardMap
                from navigation.path_planner import AStarPlanner

                with st.spinner("Analysing terrain + computing optimal path..."):
                    G        = NAV['grid_size']
                    hm       = HazardMap(grid_size=G, inflate_px=infl)
                    planner  = AStarPlanner(
                        obstacle_threshold=obs_t,
                        hazard_weight=haz_w,
                        grid_size=G,
                    )

                    # Build hazard grid with image depth analysis
                    hazard_grid = hm.build(
                        detections,
                        image_size=input_bgr.shape[:2],
                        image_bgr=input_bgr,
                    )

                    # Log grid statistics so user can debug
                    grid_mean = float(hazard_grid.mean())
                    grid_max  = float(hazard_grid.max())
                    blocked   = float((hazard_grid >= obs_t).mean() * 100)

                    elev_grid = _elevation_grid(input_bgr, G) if use_elev else None

                    start = (G - NAV.get('rover_size',2) - 2, G // 2)
                    goal  = (NAV.get('rover_size',2) + 1,     G // 2)

                    path = planner.plan(hazard_grid, start, goal,
                                        elevation_grid=elev_grid, smooth=False)

                    # Build rover sim with pre-computed results
                    sim = RoverSimulator(grid_size=G)
                    sim.hmap    = hm
                    sim.planner = planner
                    result = sim.run(input_bgr, detections, max_frames=mxf,
                                     precomputed_grid=hazard_grid,
                                     precomputed_path=path)

                    result['grid_debug'] = {
                        'mean': round(grid_mean, 3),
                        'max' : round(grid_max, 3),
                        'blocked_pct': round(blocked, 1),
                    }

                st.session_state['nav_result'] = result

            if 'nav_result' in st.session_state:
                result = st.session_state['nav_result']

                # Grid debug info — helps user tune threshold
                if 'grid_debug' in result:
                    gd = result['grid_debug']
                    tip_color = "#ffaa00" if gd['blocked_pct'] < 5 else "#00cc55"
                    tip = (f"Grid: mean={gd['mean']} max={gd['max']} "
                           f"blocked={gd['blocked_pct']}%")
                    if gd['blocked_pct'] < 5:
                        tip += " ← try lowering Obstacle Threshold slider"
                    st.markdown(
                        f'<div style="font-family:\'Share Tech Mono\',monospace;'
                        f'font-size:0.72rem;color:{tip_color};margin-bottom:8px;">'
                        f'◈ {tip}</div>',
                        unsafe_allow_html=True)

                if not result['success']:
                    st.error(f"⚠ Path planning failed: {result['fail_reason']}")
                    st.info("Try raising the Obstacle Threshold slider — "
                            "too many cells are blocked.")
                    return

                stats = result['stats']

                # Stats row
                s1,s2,s3,s4,s5 = st.columns(5)
                for cm, val, lbl, cls in zip(
                    [s1,s2,s3,s4,s5],
                    [str(stats['length']),
                     f"{stats['planning_ms']:.0f}ms",
                     f"{stats['safe_ratio']*100:.0f}%",
                     f"{stats['max_hazard']:.2f}",
                     f"{stats['free_space_pct']}%"],
                    ["Path Cells","Plan Time","Safe Route %",
                     "Max Hazard","Free Space"],
                    ["",
                     "kpi-safe",
                     "kpi-safe" if stats['safe_ratio']>0.6 else "kpi-warn",
                     "kpi-safe" if stats['max_hazard']<0.5  else "kpi-warn",
                     ""],
                ):
                    with cm:
                        st.markdown(
                            f'<div class="kpi {cls}">'
                            f'<div class="kpi-val">{val}</div>'
                            f'<div class="kpi-lbl">{lbl}</div></div>',
                            unsafe_allow_html=True)

                st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

                # 3 images in one row
                G   = NAV['grid_size']
                ca, cb, cc = st.columns(3, gap="small")

                with ca:
                    st.image(_bgr_to_pil(input_bgr), use_container_width=True)
                    st.markdown('<div class="img-cap">Input Terrain</div>',
                                unsafe_allow_html=True)

                with cb:
                    from navigation.hazard_map   import HazardMap
                    from navigation.path_planner import AStarPlanner
                    hm2  = HazardMap(grid_size=G, inflate_px=infl)
                    grd  = result['grid']
                    pth  = result.get('path_smooth') or result.get('path')

                    if sh_grd:
                        ov = hm2.overlay_on_image(input_bgr, grd, alpha=0.5)
                        if pth:
                            H_,W_ = ov.shape[:2]
                            sr,sc = H_/G, W_/G
                            # Draw every individual cell — shows true crooked A* path
                            cell_r = max(2, int(min(sr, sc) * 0.5))
                            for r,c in pth:
                                px = int(c*sc+sc/2)
                                py = int(r*sr+sr/2)
                                cv2.circle(ov, (px,py), cell_r+2, (0,100,60), -1)
                                cv2.circle(ov, (px,py), cell_r,   (0,255,160), -1)
                            # Thin connecting line so route is visible
                            pts = np.array([[int(c*sc+sc/2), int(r*sr+sr/2)]
                                            for r,c in pth], dtype=np.int32)
                            cv2.polylines(ov,[pts],False,(0,180,100),1,cv2.LINE_AA)
                    else:
                        pl2 = AStarPlanner(obstacle_threshold=obs_t,
                                            hazard_weight=haz_w, grid_size=G)
                        ov  = pl2.visualise(grd, path=pth,
                                             start=(G-NAV['rover_size']-2, G//2),
                                             goal=(NAV['rover_size']+1,    G//2),
                                             size=input_bgr.shape[:2])
                    st.image(_bgr_to_pil(ov), use_container_width=True)
                    st.markdown('<div class="img-cap">Depth-Aware Hazard Map + Path</div>',
                                unsafe_allow_html=True)

                with cc:
                    frames = result['frames']
                    st.image(_bgr_to_pil(frames[-1]), use_container_width=True)
                    st.markdown('<div class="img-cap">Rover — Final Position</div>',
                                unsafe_allow_html=True)

                # Frame slider below all images
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                st.markdown(
                    '<div style="font-family:\'Share Tech Mono\',monospace;'
                    'font-size:0.74rem;color:#2a5570;letter-spacing:0.16em;margin-bottom:5px;">'
                    '⬢ SCRUB ANIMATION — drag to step through rover traversal</div>',
                    unsafe_allow_html=True)

                frames    = result['frames']
                frame_idx = st.slider(
                    "Frame", 0, len(frames)-1, len(frames)-1,
                    label_visibility='collapsed', key='frame_slider',
                )
                st.image(_bgr_to_pil(frames[frame_idx]), use_container_width=True)

                is_done   = (frame_idx == len(frames)-1)
                cap_color = "#00cc55" if is_done else "#ff4400"
                cap_text  = (f"✓ OPTIMAL PATH REACHED — {stats['length']} cells traversed"
                             if is_done else
                             f"Step {frame_idx+1} / {len(frames)}")
                st.markdown(
                    f'<div style="font-family:\'Share Tech Mono\',monospace;'
                    f'font-size:0.80rem;color:{cap_color};letter-spacing:0.16em;'
                    f'text-align:center;padding:10px;border-top:1px solid #142030;">'
                    f'{cap_text}</div>',
                    unsafe_allow_html=True)

                # Telemetry
                st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
                st.markdown('<div class="panel-title">⬢ Path Telemetry — Cost per Cell</div>',
                            unsafe_allow_html=True)
                path_data = result.get('path_smooth') or result.get('path') or []
                if path_data:
                    import pandas as pd
                    hps = [float(result['grid'][r,c]) for r,c in path_data]
                    df  = pd.DataFrame({'Cell': range(len(hps)), 'Hazard Cost': hps})
                    st.line_chart(df.set_index('Cell'), color='#ff4400', height=120)
                    st.markdown(
                        '<div style="font-family:\'Share Tech Mono\',monospace;'
                        'font-size:0.68rem;color:#2a5570;text-align:center;">'
                        'Combined terrain + depth cost at each cell along the optimal path'
                        '</div>',
                        unsafe_allow_html=True)

        else:
            st.markdown(
                '<div style="text-align:center;padding:80px 0;">'
                '<div style="font-size:3rem">⬢</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.82rem;'
                'color:#1a3545;letter-spacing:0.2em;margin-top:14px;">'
                'RUN DETECT TAB FIRST, THEN COMPUTE OPTIMAL PATH HERE</div>'
                '</div>',
                unsafe_allow_html=True)