"""
navigation/hazard_map.py
=========================
FIXED: hazard grid was too uniformly "safe" (all green) causing straight paths.
Now uses aggressive texture + edge analysis so rocky terrain produces real obstacles.
"""

import numpy as np
import cv2


class HazardMap:
    def __init__(self, grid_size: int = 64, inflate_px: int = 3):
        self.grid_size  = grid_size
        self.inflate_px = inflate_px

    def build(self, detections: list,
              image_size: tuple = (256, 256),
              image_bgr: np.ndarray = None) -> np.ndarray:
        G    = self.grid_size
        grid = np.zeros((G, G), dtype=np.float32)

        # ── Layer 1: Image-derived terrain risk ──────────────────
        if image_bgr is not None:
            grid = self._terrain_from_image(image_bgr, G)

        # ── Layer 2: YOLO detections ──────────────────────────────
        for det in detections:
            x1n, y1n, x2n, y2n = det['box_norm']
            r1 = max(0, int(y1n * G));  r2 = min(G, int(y2n * G) + 1)
            c1 = max(0, int(x1n * G));  c2 = min(G, int(x2n * G) + 1)
            conf = det['confidence']
            if det['is_hazard']:
                val = min(1.0, 0.65 + 0.35 * conf)
                grid[r1:r2, c1:c2] = np.maximum(grid[r1:r2, c1:c2], val)
            else:
                grid[r1:r2, c1:c2] = np.minimum(grid[r1:r2, c1:c2], 0.15)

        # ── Layer 3: Safety inflation ─────────────────────────────
        if self.inflate_px > 0:
            mask   = (grid > 0.65).astype(np.uint8)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.inflate_px*2+1, self.inflate_px*2+1))
            dilated = cv2.dilate(mask, kernel)
            grid[dilated > 0] = np.maximum(grid[dilated > 0], 0.68)

        return np.clip(grid, 0.0, 1.0)

    def _terrain_from_image(self, image_bgr: np.ndarray,
                              grid_size: int) -> np.ndarray:
        """
        Multi-channel terrain risk:
          Rock texture  → high edge density → HIGH risk
          Dark patches  → trenches/shadows  → HIGH risk
          Bright flat   → safe sandy ground → LOW risk
        """
        G     = grid_size
        small = cv2.resize(image_bgr, (G * 4, G * 4), interpolation=cv2.INTER_AREA)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # --- Texture: Laplacian variance in each cell ---
        lap     = cv2.Laplacian(gray, cv2.CV_32F)
        lap_abs = np.abs(lap)
        # Downsample to grid by mean-pooling
        texture_grid = self._pool(lap_abs, G)
        # Normalise: values above 30 are rocky
        texture_risk = np.clip(texture_grid / 40.0, 0, 1)

        # --- Edge density via Canny ---
        edges    = cv2.Canny(gray, 25, 75).astype(np.float32) / 255.0
        edge_grid = self._pool(edges, G)
        edge_risk = np.clip(edge_grid * 2.5, 0, 1)

        # --- Darkness = trench/shadow ---
        gray_f    = gray.astype(np.float32)
        dark_pool = self._pool(gray_f, G)
        dark_risk = np.clip((70.0 - dark_pool) / 70.0, 0, 1)   # dark < 70 = high risk

        # --- Very bright = specular rock face ---
        bright_risk = np.clip((dark_pool - 200.0) / 55.0, 0, 1)

        # Combine: texture is dominant (most reliable for rocks)
        combined = (texture_risk * 0.45 +
                    edge_risk    * 0.30 +
                    dark_risk    * 0.15 +
                    bright_risk  * 0.10)

        return np.clip(combined, 0, 1).astype(np.float32)

    @staticmethod
    def _pool(arr: np.ndarray, grid_size: int) -> np.ndarray:
        """Average-pool a (H,W) array down to (grid_size, grid_size)."""
        H, W   = arr.shape
        bh, bw = H // grid_size, W // grid_size
        out    = np.zeros((grid_size, grid_size), dtype=np.float32)
        for r in range(grid_size):
            for c in range(grid_size):
                out[r, c] = arr[r*bh:(r+1)*bh, c*bw:(c+1)*bw].mean()
        return out

    def colorise(self, grid: np.ndarray, size: tuple = None) -> np.ndarray:
        G    = self.grid_size
        hmap = np.zeros((G, G, 3), dtype=np.uint8)
        for r in range(G):
            for c in range(G):
                v = float(grid[r, c])
                if v < 0.30:
                    hmap[r,c] = (0, max(60, int(120 - v*100)), 0)      # dark green
                elif v < 0.60:
                    t = (v-0.30)/0.30
                    hmap[r,c] = (0, int(120*(1-t)), int(160*t))         # green→blue
                else:
                    t = min((v-0.60)/0.40, 1.0)
                    hmap[r,c] = (0, 0, int(160+95*t))                   # blue→red

        if size:
            h, w = size[:2]
            hmap = cv2.resize(hmap, (w, h), interpolation=cv2.INTER_NEAREST)
        return hmap

    def overlay_on_image(self, image_bgr: np.ndarray,
                          grid: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        hmap = self.colorise(grid, size=image_bgr.shape[:2])
        return cv2.addWeighted(image_bgr, 1-alpha, hmap, alpha, 0)

    def to_binary(self, grid, threshold=0.70):
        return grid >= threshold

    def free_space_ratio(self, grid, threshold=0.50):
        return float((grid < threshold).sum()) / grid.size