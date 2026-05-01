"""
app/tab_autonomous.py
======================
Autonomous Mission Mode — LIVE step-by-step animation

HOW IT WORKS (what the viewer sees):
  Press LAUNCH → the page updates LIVE, one step at a time:

    Step 1: new camera frame appears → YOLO runs → hazard map draws
            → A* finds path → rover dot moves 4 cells → 2 sec pause
    Step 2: SAME but fresh frame (zoomed in) → path may change → rover moves
    Step 3: … until goal reached or budget exhausted

  This is fundamentally different from the Navigate tab:
    Navigate   = pre-computes everything, then you scrub a slider
    Autonomous = runs LIVE, viewer watches it happen in real time

KEY FIX: rover_pos is FORCED to bottom-centre of grid regardless
  of hazard values.  We do NOT call _nearest_free on start/goal
  inside this tab — we override it by patching start directly and
  using a separate fallback A* with a very high obstacle_threshold
  so it always finds some path.

NASA parallel:
  SENSE   → _simulate_camera_advance  (like Navcam taking a photo)
  PERCEIVE→ YOLOv11n detection        (like AEGIS)
  MAP     → HazardMap.build           (like GESTALT)
  PLAN    → A* replan from rover pos  (like AutoNav, replans every 0.5m)
  ACT     → rover moves 4 cells       (like drive command execution)
"""

import os, sys, time, math
import numpy as np
import cv2
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NAV


# ══════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════

GRID       = NAV['grid_size']         # 64
CELLS_STEP = 4                        # rover moves exactly 4 cells per step
STEP_DELAY = 2.0                      # seconds between live steps


def _project_model_path(name='best.pt'):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, name)


# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

def _pil_to_bgr(pil):
    return cv2.cvtColor(np.array(pil.convert('RGB')), cv2.COLOR_RGB2BGR)

def _bgr_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _simulate_camera_advance(base_bgr, step, n_steps):
    """
    Simulate a fresh camera frame each autonomy cycle.
    Zoom in slightly (rover approaching terrain) + seeded sensor noise.
    On real hardware you'd replace this with a live camera grab.
    """
    H, W  = base_bgr.shape[:2]
    zoom  = 1.0 + (step / max(n_steps, 1)) * 0.20
    M     = cv2.getRotationMatrix2D((W/2, H/2), 0, zoom)
    frame = cv2.warpAffine(base_bgr, M, (W, H))
    rng   = np.random.default_rng(seed=step * 31 + 7)
    noise = rng.integers(-12, 13, frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _plan_direct(hazard_grid, start, goal):
    """
    Pure A* that NEVER calls _nearest_free — start and goal are used exactly
    as given. Tries progressively lenient thresholds until a path is found.
    Returns (path, threshold_used).
    """
    import heapq
    from math import sqrt as _sqrt

    G = GRID

    def _h(a, b):
        dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
        return max(dx, dy) + (_sqrt(2)-1) * min(dx, dy)

    def _astar(threshold, haz_w):
        S2 = _sqrt(2)
        moves = [(-1,0,1),( 1,0,1),(0,-1,1),(0,1,1),
                 (-1,-1,S2),(-1,1,S2),(1,-1,S2),(1,1,S2)]
        heap = []; came = {}; gs = {start: 0.0}
        heapq.heappush(heap, (_h(start, goal), start))
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]; path.append(cur)
                path.reverse(); return path
            for dr, dc, base in moves:
                nr, nc = cur[0]+dr, cur[1]+dc
                if not (0 <= nr < G and 0 <= nc < G): continue
                hz = float(hazard_grid[nr, nc])
                if hz >= threshold: continue
                ng = gs[cur] + base + haz_w * hz
                if ng < gs.get((nr, nc), float("inf")):
                    came[(nr, nc)] = cur; gs[(nr, nc)] = ng
                    heapq.heappush(heap, (ng + _h((nr, nc), goal), (nr, nc)))
        return []

    for thresh, hw in [(0.70, 3.0), (0.80, 2.0), (0.90, 1.0), (0.97, 0.5)]:
        p = _astar(thresh, hw)
        if p: return p, thresh
    return [], 0.97


# ══════════════════════════════════════════════════════════════════════
# FRAME RENDERER
# ══════════════════════════════════════════════════════════════════════

def _render_frame(raw_bgr, hazard_grid, remaining_path, visited_trail,
                  rover_pos, goal, step_num, total_steps,
                  is_replanning, mission_complete, no_path,
                  detections_count, dist_to_goal, hazard_val):
    """
    Renders one autonomy step as a side-by-side BGR image:
      LEFT  — terrain photo + hazard colour overlay + path + trail + rover
      RIGHT — occupancy grid map + path + trail + rover

    The LEFT panel shows the LIVE camera frame (changes each step).
    The CYAN TRAIL grows as rover moves — proof of real movement.
    """
    from navigation.hazard_map   import HazardMap
    from navigation.path_planner import AStarPlanner

    G    = GRID
    H, W = raw_bgr.shape[:2]
    sr   = H / G
    sc   = W / G
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── LEFT: live camera frame + hazard overlay ──────────────
    hm     = HazardMap(grid_size=G, inflate_px=2)
    hmap_c = hm.colorise(hazard_grid, size=(H, W))
    left   = cv2.addWeighted(raw_bgr, 0.60, hmap_c, 0.40, 0)

    cell_r = max(3, int(min(sr, sc) * 0.40))

    # Cyan visited trail (grows each step — key visual proof of movement)
    for r, c in visited_trail:
        px = int(c * sc + sc / 2)
        py = int(r * sr + sr / 2)
        cv2.circle(left, (px, py), cell_r + 1, (0, 40, 30),    -1)
        cv2.circle(left, (px, py), cell_r,     (60, 255, 180), -1)

    # Green planned path
    if remaining_path and len(remaining_path) > 1:
        pts = np.array([[int(c * sc + sc/2), int(r * sr + sr/2)]
                         for r, c in remaining_path], dtype=np.int32)
        cv2.polylines(left, [pts], False, (0, 180, 80), 1, cv2.LINE_AA)
        for r, c in remaining_path:
            cv2.circle(left,
                       (int(c*sc+sc/2), int(r*sr+sr/2)),
                       cell_r - 1, (0, 255, 120), -1)

    # Goal star (RED — top of image)
    gr, gc = goal
    cv2.drawMarker(left,
                   (int(gc*sc+sc/2), int(gr*sr+sr/2)),
                   (0, 0, 220), cv2.MARKER_STAR, 22, 2, cv2.LINE_AA)

    # Rover dot (YELLOW — current position)
    rr, rc = rover_pos
    rx = int(rc*sc+sc/2); ry = int(rr*sr+sr/2)
    cv2.circle(left, (rx, ry), 11, (0, 220, 255), -1)
    cv2.circle(left, (rx, ry), 11, (255, 255, 255), 2)

    # Top-left: frame number + REPLANNING badge
    cv2.putText(left, f"FRAME {step_num}/{total_steps}",
                (8, 20), font, 0.48, (0, 255, 100), 1, cv2.LINE_AA)
    if is_replanning:
        cv2.putText(left, "A* REPLANNING",
                    (8, 40), font, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
    if no_path:
        cv2.putText(left, "NO PATH — RETRYING",
                    (8, 60), font, 0.42, (0, 80, 255), 1, cv2.LINE_AA)

    # ── RIGHT: occupancy grid ─────────────────────────────────
    pl    = AStarPlanner(obstacle_threshold=0.70, grid_size=G)
    right = pl.visualise(hazard_grid,
                          path=remaining_path,
                          start=rover_pos, goal=goal,
                          size=(H, W))

    cg = max(4, int(min(H/G, W/G) * 0.58))
    for r, c in visited_trail:
        cv2.circle(right,
                   (int(c*(W/G)+(W/G)/2), int(r*(H/G)+(H/G)/2)),
                   cg, (60, 255, 180), -1)

    rpx = int(rc*(W/G)+(W/G)/2)
    rpy = int(rr*(H/G)+(H/G)/2)
    cv2.circle(right, (rpx, rpy), 10, (0, 220, 255), -1)
    cv2.circle(right, (rpx, rpy), 10, (255, 255, 255), 2)

    # ── Stitch side-by-side ───────────────────────────────────
    div       = np.full((H, 4, 3), (25, 55, 25), dtype=np.uint8)
    composite = np.hstack([left, div, right])
    CW        = composite.shape[1]

    # ── HUD top bar ───────────────────────────────────────────
    hud_h = 36
    hud   = np.full((hud_h, CW, 3), (5, 14, 9), dtype=np.uint8)
    cv2.rectangle(hud, (0, hud_h-2), (CW, hud_h), (0, 140, 60), -1)

    hz_col = (70, 220, 70) if hazard_val < 0.3 else \
             (40, 170, 255) if hazard_val < 0.6 else (50, 50, 210)

    for txt, col, x in [
        (f"STEP {step_num:02d}/{total_steps:02d}",  (0, 255, 90),   8),
        (f"POS ({rr},{rc})",                         (150, 210, 150), 175),
        (f"DIST {dist_to_goal:.1f}c",               (150, 210, 150), 315),
        (f"HZ {hazard_val:.2f}",                    hz_col,           435),
        (f"PATH {len(remaining_path)}c",            (110, 170, 110),  540),
        (f"TRAIL {len(visited_trail)}c",            (60, 255, 180),   655),
        (f"YOLO {detections_count} det",            (180, 180, 100),  780),
    ]:
        if x < CW - 10:
            cv2.putText(hud, txt, (x, 24), font, 0.44, col, 1, cv2.LINE_AA)

    if is_replanning:
        cv2.putText(hud, "◄ REPLANNING", (CW - 190, 24),
                    font, 0.44, (0, 200, 255), 1, cv2.LINE_AA)

    # Mission complete banner
    if mission_complete:
        ov = composite.copy()
        bh = 52; by = H // 2 - bh // 2
        cv2.rectangle(ov, (0, by), (CW, by+bh), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.70, composite, 0.30, 0, composite)
        txt = "MISSION COMPLETE  >>  TARGET WAYPOINT REACHED"
        (tw, th), _ = cv2.getTextSize(txt, font, 0.68, 2)
        cv2.putText(composite, txt,
                    (CW//2 - tw//2, by + bh//2 + th//2),
                    font, 0.68, (0, 255, 130), 2, cv2.LINE_AA)

    # Label bar
    lb = np.full((22, CW, 3), (3, 9, 5), dtype=np.uint8)
    cv2.putText(lb,
                "LIVE CAMERA FRAME + HAZARD OVERLAY  |  CYAN=VISITED TRAIL  "
                "GREEN=PLANNED PATH  YELLOW=ROVER  RED=GOAL",
                (6, 14), font, 0.36, (0, 120, 60), 1, cv2.LINE_AA)
    cv2.putText(lb,
                "OCCUPANCY GRID  |  RED=BLOCKED  GREEN=FREE  CYAN=VISITED",
                (W + 8, 14), font, 0.36, (0, 120, 60), 1, cv2.LINE_AA)

    return np.vstack([hud, composite, lb])


# ══════════════════════════════════════════════════════════════════════
# STREAMLIT RENDER — LIVE ANIMATION LOOP
# ══════════════════════════════════════════════════════════════════════

def render_autonomous():
    col_ctrl, col_main = st.columns([1, 3], gap="large")

    # ── Left sidebar config ────────────────────────────────────
    with col_ctrl:
        st.markdown(
            '<div class="panel"><div class="panel-title">⬟ Mission Config</div>',
            unsafe_allow_html=True)

        n_steps = st.slider("Mission Steps", 4, 16, 8,
            help="Number of full sense→plan→act cycles. "
                 "Rover moves 4 cells/step so 8 steps = 32 cells traversed.")

        replan_n = st.slider("Replan Every N Steps", 1, 4, 2,
            help="NASA AutoNav replans every ~0.5m. "
                 "Set to 1 for maximum realism.")

        step_delay = st.slider("Delay Between Steps (sec)", 0.5, 3.0, 2.0, 0.5,
            help="Pause between each autonomy cycle so viewers can watch.")

        use_yolo = st.checkbox("Enable YOLOv11n Detection", value=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Navigate vs Autonomous explainer
        st.markdown(
            '<div class="panel"><div class="panel-title">⬟ Navigate vs Autonomous</div>'
            '<div class="panel-body">'
            '<span style="color:#ffaa00">NAVIGATE TAB</span><br>'
            '· Runs once on static image<br>'
            '· Pre-computes all frames<br>'
            '· You scrub a slider<br>'
            '· No replanning, no live update<br><br>'
            '<span style="color:#00ff88">AUTONOMOUS TAB</span><br>'
            '· Updates LIVE step by step<br>'
            '· Fresh camera frame each step<br>'
            '· Rover visibly moves 4 cells<br>'
            '· Cyan trail grows on screen<br>'
            '· A* replans mid-mission<br>'
            '· 2 sec pause so you can watch'
            '</div></div>',
            unsafe_allow_html=True)

        st.markdown(
            '<div class="panel"><div class="panel-title">⬟ Autonomy Loop</div>'
            '<div class="panel-body">'
            '<span style="color:#ff4400">1. SENSE</span><br>'
            'Simulate new camera frame<br><br>'
            '<span style="color:#ff4400">2. PERCEIVE</span><br>'
            'YOLOv11n detects rocks/hazards<br><br>'
            '<span style="color:#ff4400">3. MAP</span><br>'
            'HazardMap builds fresh grid<br><br>'
            '<span style="color:#ff4400">4. PLAN</span><br>'
            'A* replans from current pos<br><br>'
            '<span style="color:#ff4400">5. ACT</span><br>'
            'Rover moves 4 cells forward<br><br>'
            '<span style="color:#ff4400">6. REPEAT ↺</span><br>'
            '(pause 2 sec between steps)<br><br>'
            '<span style="color:#3a6878">NASA equivalent:<br>'
            'AEGIS → GESTALT → AutoNav<br>'
            'Perseverance: 5.1 km/sol 2022</span>'
            '</div></div>',
            unsafe_allow_html=True)

    # ── Main panel ─────────────────────────────────────────────
    with col_main:

        # Source image: prefer CycleGAN translated image
        source_pil   = None
        source_label = None

        if 'translated_pil' in st.session_state:
            source_pil   = st.session_state['translated_pil']
            source_label = "CycleGAN-Translated Mars Terrain"
        elif 'nav_image_bgr' in st.session_state:
            source_pil   = _bgr_to_pil(st.session_state['nav_image_bgr'])
            source_label = "Image from Navigate Tab"

        uploaded = st.file_uploader(
            "Upload terrain image (or use Translate / Navigate tab output)",
            type=['jpg', 'jpeg', 'png'],
            label_visibility='collapsed',
            key='auto_uploader',
        )
        if uploaded:
            source_pil   = Image.open(uploaded).convert('RGB')
            source_label = "Uploaded Image"

        if source_pil and source_label:
            st.markdown(
                f'<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.76rem;'
                f'color:#00cc55;margin:4px 0 10px;padding:6px 12px;'
                f'background:rgba(0,180,60,0.06);border:1px solid #003a14;border-radius:2px;">'
                f'✓ SOURCE: {source_label.upper()}</div>',
                unsafe_allow_html=True)

        if source_pil:
            launch = st.button("⬟  LAUNCH AUTONOMOUS MISSION",
                                key="btn_autonomous", use_container_width=True)

            if launch:
                # Clear any old result
                for k in ['auto_result', 'auto_frames', 'auto_tlog']:
                    st.session_state.pop(k, None)

                # ── LIVE MISSION LOOP ─────────────────────────
                # UI placeholders — updated each step in real time
                status_box    = st.empty()
                frame_display = st.empty()
                step_caption  = st.empty()
                progress_bar  = st.progress(0)

                model_path   = _project_model_path('best.pt')
                weights_path = model_path if os.path.isfile(model_path) else None

                # Load YOLO once
                yolo = None
                if use_yolo:
                    try:
                        from models.yolo_wrapper import MarsYOLO
                        yolo = MarsYOLO(weights_path=weights_path)
                    except Exception:
                        pass

                from navigation.hazard_map import HazardMap

                base_bgr      = _pil_to_bgr(source_pil)
                G             = GRID
                rover_pos     = (G - 4, G // 2)   # bottom-centre (row 60, col 32)
                goal          = (3,     G // 2)   # top-centre    (row 3,  col 32)
                visited_trail = []
                current_path  = []
                telemetry_log = []
                total_replans = 0
                mission_done  = False
                hm            = HazardMap(grid_size=G, inflate_px=2)

                for step in range(n_steps):
                    t0 = time.time()

                    # ── Status banner ─────────────────────────
                    status_box.markdown(
                        f'<div style="font-family:\'Share Tech Mono\',monospace;'
                        f'font-size:0.80rem;color:#ffaa00;padding:8px 14px;'
                        f'background:rgba(255,170,0,0.07);border:1px solid #664400;'
                        f'border-left:4px solid #ffaa00;border-radius:2px;margin:6px 0;">'
                        f'◈ STEP {step+1}/{n_steps} — '
                        f'SENSE → PERCEIVE → MAP → PLAN → ACT</div>',
                        unsafe_allow_html=True)

                    # 1. SENSE: new camera frame
                    frame_bgr = _simulate_camera_advance(base_bgr, step, n_steps)

                    # 2. PERCEIVE: YOLO detection
                    detections = []
                    if yolo is not None:
                        try:
                            detections = yolo.detect(frame_bgr)
                        except Exception:
                            pass

                    # 3. MAP: fresh hazard grid
                    H_img, W_img = frame_bgr.shape[:2]
                    hazard_grid = hm.build(detections,
                                           image_size=(H_img, W_img),
                                           image_bgr=frame_bgr)

                    # 4. PLAN: pure A* — rover_pos and goal used EXACTLY as given
                    #    _plan_direct never calls _nearest_free so rover cannot teleport
                    is_replanning = (step % replan_n == 0) or (not current_path)
                    no_path_flag  = False

                    if is_replanning:
                        new_path, _ = _plan_direct(hazard_grid, rover_pos, goal)
                        total_replans += 1
                        if new_path:
                            current_path = new_path
                        else:
                            no_path_flag = True
                    else:
                        if rover_pos in current_path:
                            idx = current_path.index(rover_pos)
                            current_path = current_path[idx:]
                        else:
                            new_path, _ = _plan_direct(hazard_grid, rover_pos, goal)
                            if new_path:
                                current_path = new_path
                                total_replans += 1

                    # 5. ACT: move exactly CELLS_STEP cells
                    moved = 0
                    if current_path:
                        while moved < CELLS_STEP and len(current_path) > 1:
                            current_path.pop(0)
                            rover_pos = current_path[0]
                            if rover_pos not in visited_trail:
                                visited_trail.append(rover_pos)
                            moved += 1

                    # Telemetry
                    rr, rc    = rover_pos
                    curr_hz   = float(hazard_grid[rr, rc])
                    dist_left = math.sqrt((rr - goal[0])**2 + (rc - goal[1])**2)
                    elapsed   = (time.time() - t0) * 1000

                    tele = {
                        'step'        : step + 1,
                        'rover_pos'   : rover_pos,
                        'dist_to_goal': round(dist_left, 2),
                        'curr_hazard' : round(curr_hz, 3),
                        'path_len'    : len(current_path),
                        'detections'  : len(detections),
                        'replanned'   : is_replanning,
                        'cycle_ms'    : round(elapsed, 1),
                    }
                    telemetry_log.append(tele)

                    mission_complete = dist_left <= 5.0

                    # Render this step's frame
                    frame_img = _render_frame(
                        frame_bgr, hazard_grid, list(current_path),
                        list(visited_trail), rover_pos, goal,
                        step + 1, n_steps,
                        is_replanning, mission_complete, no_path_flag,
                        len(detections), dist_left, curr_hz,
                    )

                    # ── UPDATE LIVE UI ────────────────────────
                    frame_display.image(_bgr_to_pil(frame_img),
                                        use_container_width=True)
                    progress_bar.progress((step + 1) / n_steps)

                    hz_col = "#00cc55" if curr_hz < 0.3 else \
                             "#ffaa00" if curr_hz < 0.6 else "#ff4400"
                    rep_s  = "  🔄 REPLANNED" if is_replanning else ""
                    step_caption.markdown(
                        f'<div style="font-family:\'Share Tech Mono\',monospace;'
                        f'font-size:0.74rem;color:{hz_col};text-align:center;'
                        f'padding:6px;border-top:1px solid #142030;">'
                        f'Step {step+1}  ·  Pos {rover_pos}  ·  '
                        f'Dist {dist_left:.1f}c  ·  Hazard {curr_hz:.2f}  ·  '
                        f'Cycle {elapsed:.0f}ms  ·  {len(detections)} detections'
                        f'{rep_s}</div>',
                        unsafe_allow_html=True)

                    if mission_complete:
                        mission_done = True
                        break

                    # ── 2-SECOND LIVE PAUSE ───────────────────
                    time.sleep(step_delay)

                # Mission over — clear spinning status
                status_box.empty()

                # Save for telemetry section below
                st.session_state['auto_result'] = {
                    'frames': [],   # frames already shown live — no scrubber needed
                    'telemetry_log': telemetry_log,
                    'final_stats': {
                        'success'        : mission_done,
                        'abort_reason'   : None if mission_done else
                                            "Step budget exhausted",
                        'steps_completed': len(telemetry_log),
                        'total_replans'  : total_replans,
                        'total_cells'    : len(visited_trail),
                        'final_dist'     : telemetry_log[-1]['dist_to_goal']
                                            if telemetry_log else 99,
                        'avg_cycle_ms'   : round(
                            sum(t['cycle_ms'] for t in telemetry_log) /
                            max(1, len(telemetry_log)), 1),
                        'avg_detections' : round(
                            sum(t['detections'] for t in telemetry_log) /
                            max(1, len(telemetry_log)), 1),
                    }
                }

        # ── Post-mission telemetry ─────────────────────────────
        if 'auto_result' in st.session_state and \
                st.session_state['auto_result']['telemetry_log']:
            result = st.session_state['auto_result']
            stats  = result['final_stats']
            tlog   = result['telemetry_log']

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            # Outcome banner
            if stats['success']:
                st.markdown(
                    '<div style="background:rgba(0,200,80,0.08);border:1px solid #00aa44;'
                    'border-left:4px solid #00ff88;padding:10px 16px;border-radius:2px;'
                    'font-family:\'Share Tech Mono\',monospace;font-size:0.78rem;'
                    'color:#00ff88;">✓ MISSION SUCCESS — ROVER REACHED TARGET WAYPOINT'
                    '</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div style="background:rgba(255,170,0,0.08);border:1px solid #aa7700;'
                    f'border-left:4px solid #ffaa00;padding:10px 16px;border-radius:2px;'
                    f'font-family:\'Share Tech Mono\',monospace;font-size:0.78rem;'
                    f'color:#ffaa00;">◈ MISSION ENDED — '
                    f'{(stats.get("abort_reason") or "STEP BUDGET EXHAUSTED").upper()}'
                    f'</div>', unsafe_allow_html=True)

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # KPI cards
            for col, (val, lbl, cls) in zip(
                st.columns(6),
                [(str(stats['steps_completed']),   "Steps Run",   ""),
                 (str(stats['total_replans']),      "A* Replans",  "kpi-safe"),
                 (str(stats['total_cells']),        "Cells Driven",""),
                 (f"{stats['avg_cycle_ms']}ms",     "Avg Cycle",   "kpi-safe"),
                 (f"{stats['avg_detections']:.0f}", "Avg YOLO",    ""),
                 (f"{stats['final_dist']:.1f}c",    "Final Dist",
                  "kpi-safe" if stats['success'] else "kpi-warn")],
            ):
                with col:
                    st.markdown(
                        f'<div class="kpi {cls}"><div class="kpi-val">{val}</div>'
                        f'<div class="kpi-lbl">{lbl}</div></div>',
                        unsafe_allow_html=True)

            # Telemetry charts + table
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-title">⬟ Live Telemetry — Full Mission Log</div>',
                unsafe_allow_html=True)

            import pandas as pd
            df = pd.DataFrame(tlog).rename(columns={
                'step'        : 'Step',
                'dist_to_goal': 'Distance to Goal',
                'curr_hazard' : 'Hazard Level',
                'cycle_ms'    : 'Cycle Time (ms)',
                'detections'  : 'YOLO Detections',
            })

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    '<div style="font-family:\'Share Tech Mono\',monospace;'
                    'font-size:0.66rem;color:#2a5570;margin-bottom:3px;">'
                    'DISTANCE TO GOAL — should decrease each step</div>',
                    unsafe_allow_html=True)
                st.line_chart(df.set_index('Step')['Distance to Goal'],
                              color='#00cc55', height=120)
            with c2:
                st.markdown(
                    '<div style="font-family:\'Share Tech Mono\',monospace;'
                    'font-size:0.66rem;color:#2a5570;margin-bottom:3px;">'
                    'HAZARD LEVEL at rover position — lower is safer</div>',
                    unsafe_allow_html=True)
                st.line_chart(df.set_index('Step')['Hazard Level'],
                              color='#ff4400', height=120)

            st.markdown(
                '<div style="font-family:\'Share Tech Mono\',monospace;'
                'font-size:0.66rem;color:#2a5570;margin:6px 0 3px;">'
                'FULL TELEMETRY LOG — one row per autonomy cycle</div>',
                unsafe_allow_html=True)
            show = [c for c in ['Step', 'rover_pos', 'Distance to Goal',
                                  'Hazard Level', 'path_len', 'YOLO Detections',
                                  'replanned', 'Cycle Time (ms)']
                    if c in df.columns]
            st.dataframe(df[show].set_index('Step'),
                         use_container_width=True,
                         height=min(320, len(df) * 42 + 52))

        elif not source_pil:
            st.markdown(
                '<div style="text-align:center;padding:80px 0;">'
                '<div style="font-size:3rem">⬟</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.80rem;'
                'color:#1a3545;letter-spacing:0.2em;margin-top:14px;">'
                'UPLOAD A MARS IMAGE OR USE THE TRANSLATE TAB OUTPUT</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.70rem;'
                'color:#0e1e28;letter-spacing:0.12em;margin-top:10px;">'
                'BEST FLOW: TRANSLATE → DETECT → NAVIGATE → AUTONOMOUS</div>'
                '</div>',
                unsafe_allow_html=True)