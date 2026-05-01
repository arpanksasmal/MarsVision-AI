"""
navigation/rover_sim.py
========================
HUD FIX: compact semi-transparent corner badge instead of giant black box
"""

import numpy as np
import cv2
import time

from navigation.hazard_map   import HazardMap
from navigation.path_planner import AStarPlanner
from config import NAV


class RoverSimulator:
    def __init__(self, grid_size: int = 64):
        self.grid_size = grid_size
        self.hmap      = HazardMap(grid_size=grid_size,
                                    inflate_px=NAV['hazard_inflate'])
        self.planner   = AStarPlanner(
            obstacle_threshold=0.75,
            hazard_weight=3.0,
            grid_size=grid_size,
        )

    def run(self, image_bgr: np.ndarray, detections: list,
            max_frames: int = 40,
            precomputed_grid: np.ndarray = None,
            precomputed_path: list = None) -> dict:

        G     = self.grid_size
        start = (G - NAV.get('rover_size', 2) - 2, G // 2)
        goal  = (NAV.get('rover_size', 2) + 1,     G // 2)
        t0    = time.time()

        # Hazard grid
        grid = precomputed_grid if precomputed_grid is not None else \
               self.hmap.build(detections,
                                image_size=image_bgr.shape[:2],
                                image_bgr=image_bgr)

        # Path
        path = precomputed_path if precomputed_path is not None else \
               self.planner.plan(grid, start, goal, smooth=True)

        planning_ms = (time.time() - t0) * 1000

        if not path:
            return {
                'success'    : False,
                'fail_reason': 'No navigable path found — all routes blocked',
                'frames'     : [self._render_failed(image_bgr)],
                'path'       : [], 'path_smooth': [], 'grid': grid, 'stats': {},
            }

        stats_raw = self.planner.path_stats(path, grid)
        free_pct  = round(self.hmap.free_space_ratio(grid) * 100, 1)
        stats     = {**stats_raw,
                     'planning_ms'   : round(planning_ms, 1),
                     'free_space_pct': free_pct}

        # Build animation frames
        n          = len(path)
        indices    = np.linspace(0, n-1, min(max_frames, n), dtype=int).tolist()
        if indices[-1] != n-1:
            indices.append(n-1)

        frames = [
            self._render_frame(image_bgr, grid, path, si, start, goal,
                                stats, i == len(indices)-1)
            for i, si in enumerate(indices)
        ]

        return {
            'success'    : True, 'fail_reason': None,
            'frames'     : frames,
            'path'       : path, 'path_smooth': path,
            'grid'       : grid, 'stats'       : stats,
        }

    # ── Frame rendering ───────────────────────────────────────

    def _render_frame(self, image_bgr, grid, path, step_idx,
                       start, goal, stats, is_final):
        G    = self.grid_size
        H, W = image_bgr.shape[:2]
        sr   = H / G
        sc   = W / G

        # Base: image + light hazard overlay
        hmap_c = self.hmap.colorise(grid, size=(H, W))
        frame  = cv2.addWeighted(image_bgr, 0.68, hmap_c, 0.32, 0)

        # Full planned path (dim)
        if len(path) > 1:
            pts = np.array([[int(c*sc+sc/2), int(r*sr+sr/2)]
                             for r,c in path], dtype=np.int32)
            cv2.polylines(frame, [pts], False, (0, 160, 100), 1, cv2.LINE_AA)

        # Completed trail — draw every cell as dot (shows true crooked path)
        done    = path[:step_idx+1]
        cell_r  = max(2, int(min(sr, sc) * 0.45))
        for r,c in path:          # full path dim
            px, py = int(c*sc+sc/2), int(r*sr+sr/2)
            cv2.circle(frame, (px,py), cell_r, (0,100,60), -1)
        for r,c in done:          # completed path bright
            px, py = int(c*sc+sc/2), int(r*sr+sr/2)
            cv2.circle(frame, (px,py), cell_r+1, (0,80,50), -1)
            cv2.circle(frame, (px,py), cell_r,   (0,255,160), -1)

        # Goal marker
        gr, gc = goal
        gx, gy = int(gc*sc+sc/2), int(gr*sr+sr/2)
        cv2.drawMarker(frame, (gx,gy), (0,0,200),
                        cv2.MARKER_STAR, 16, 2, cv2.LINE_AA)

        # Rover dot
        rr, rc = path[step_idx]
        rx, ry = int(rc*sc+sc/2), int(rr*sr+sr/2)
        cv2.circle(frame, (rx,ry), 8, (0, 200, 255), -1)
        cv2.circle(frame, (rx,ry), 8, (255,255,255), 1)

        # ── COMPACT HUD — small badge in bottom-left corner only ──
        curr_hz = float(grid[rr, rc])
        if curr_hz < 0.3:
            st_col = (80, 220, 80);  st_txt = "SAFE"
        elif curr_hz < 0.6:
            st_col = (40, 180, 255); st_txt = "CAUTION"
        else:
            st_col = (60, 60, 220);  st_txt = "DANGER"

        # Semi-transparent small box — bottom-left, only 4 lines, compact
        bw, bh = 170, 72
        bx, by = 6, H - bh - 6
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx, by), (bx+bw, by+bh), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (30, 70, 30), 1)

        font  = cv2.FONT_HERSHEY_SIMPLEX
        fsize = 0.38
        lh    = 16
        y0    = by + 14

        cv2.putText(frame,
                    f"STEP {step_idx+1}/{len(path)}",
                    (bx+6, y0), font, fsize, (160, 200, 160), 1)
        cv2.putText(frame,
                    f"STATUS: {st_txt}",
                    (bx+6, y0+lh), font, fsize, st_col, 1)
        cv2.putText(frame,
                    f"HAZARD: {curr_hz:.2f}",
                    (bx+6, y0+lh*2), font, fsize, (160, 160, 160), 1)
        safe_pct = int(stats['safe_ratio']*100)
        sc_col   = (80, 200, 80) if safe_pct > 60 else (40, 180, 255)
        cv2.putText(frame,
                    f"SAFE:   {safe_pct}%",
                    (bx+6, y0+lh*3), font, fsize, sc_col, 1)

        # ── Final frame: thin banner only, not full-width block ──
        if is_final:
            banner_h = 30
            ban_y    = H // 2 - banner_h // 2
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (0, ban_y), (W, ban_y+banner_h), (0,0,0), -1)
            cv2.addWeighted(overlay2, 0.70, frame, 0.30, 0, frame)

            txt   = "OPTIMAL PATH REACHED"
            (tw, th), _ = cv2.getTextSize(txt, font, 0.60, 2)
            cv2.putText(frame, txt,
                        (W//2 - tw//2, ban_y + banner_h//2 + th//2),
                        font, 0.60, (0, 255, 150), 2, cv2.LINE_AA)

        return frame

    def _render_failed(self, image_bgr):
        frame = image_bgr.copy()
        H, W  = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, H//2-30), (W, H//2+30), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, "NO PATH FOUND",
                    (W//2-110, H//2+8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,200), 2, cv2.LINE_AA)
        return frame