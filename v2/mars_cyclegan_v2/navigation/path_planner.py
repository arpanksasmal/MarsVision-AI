"""
navigation/path_planner.py
===========================
A* planner. Key fix: obstacle_threshold lowered to 0.55 by default
so the hazard map actually blocks cells and forces the path to curve.
"""

import numpy as np
import heapq
import cv2
from math import sqrt


class AStarPlanner:
    def __init__(self, obstacle_threshold: float = 0.55,
                 hazard_weight: float = 4.0,
                 grid_size: int = 64):
        self.obstacle_threshold = obstacle_threshold
        self.hazard_weight      = hazard_weight
        self.grid_size          = grid_size

    def plan(self, hazard_grid: np.ndarray,
             start: tuple, goal: tuple,
             elevation_grid: np.ndarray = None,
             smooth: bool = True) -> list:
        G     = self.grid_size
        start = self._nearest_free(hazard_grid, start)
        goal  = self._nearest_free(hazard_grid, goal)
        if start is None or goal is None:
            return []

        SQRT2 = sqrt(2)
        moves = [(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),
                 (-1,-1,SQRT2),(-1,1,SQRT2),(1,-1,SQRT2),(1,1,SQRT2)]

        open_heap = []
        came_from = {}
        g_score   = {start: 0.0}
        heapq.heappush(open_heap, (self._h(start, goal), start))

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = self._reconstruct(came_from, cur)
                return self.smooth_path(hazard_grid, path) if smooth else path

            for dr, dc, base in moves:
                nr, nc = cur[0]+dr, cur[1]+dc
                if not (0 <= nr < G and 0 <= nc < G):
                    continue
                hz = float(hazard_grid[nr, nc])
                if hz >= self.obstacle_threshold:
                    continue

                elev_pen = 0.0
                if elevation_grid is not None:
                    dh = abs(float(elevation_grid[nr,nc]) -
                              float(elevation_grid[cur[0],cur[1]]))
                    elev_pen = dh * 5.0

                new_g = g_score[cur] + base + self.hazard_weight * hz + elev_pen
                if new_g < g_score.get((nr,nc), float('inf')):
                    came_from[(nr,nc)] = cur
                    g_score[(nr,nc)]   = new_g
                    heapq.heappush(open_heap,
                                   (new_g + self._h((nr,nc), goal), (nr,nc)))
        return []

    def smooth_path(self, hazard_grid, path):
        if len(path) < 3:
            return path
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._los(hazard_grid, path[i], path[j]):
                    break
                j -= 1
            smoothed.append(path[j])
            i = j
        return smoothed

    def visualise(self, hazard_grid, path=None, start=None, goal=None, size=None):
        G   = self.grid_size
        vis = np.zeros((G, G, 3), dtype=np.uint8)
        for r in range(G):
            for c in range(G):
                v = float(hazard_grid[r,c])
                if v >= self.obstacle_threshold:
                    vis[r,c] = (20, 20, 180)
                elif v > 0.35:
                    t = (v-0.35)/0.35
                    vis[r,c] = (0, int(100*(1-t)), int(140*t))
                else:
                    vis[r,c] = (0, int(60+80*(1-v/0.35)), 0)
        if path:
            for r,c in path:
                vis[r,c] = (0,230,230)
        if start:
            r,c=start; vis[max(0,r-1):min(G,r+2), max(0,c-1):min(G,c+2)]=(0,220,80)
        if goal:
            r,c=goal; vis[max(0,r-2):min(G,r+3), max(0,c-2):min(G,c+3)]=(0,0,220)
        if size:
            h,w=size[:2]; vis=cv2.resize(vis,(w,h),interpolation=cv2.INTER_NEAREST)
        return vis

    def path_stats(self, path, hazard_grid):
        if not path:
            return {'length':0,'avg_hazard':0,'max_hazard':0,'safe_ratio':0}
        hvals = [float(hazard_grid[r,c]) for r,c in path]
        safe  = sum(1 for h in hvals if h < 0.35) / len(hvals)
        return {
            'length'    : len(path),
            'avg_hazard': round(float(np.mean(hvals)),3),
            'max_hazard': round(float(np.max(hvals)),3),
            'safe_ratio': round(safe,3),
        }

    @staticmethod
    def _h(a, b):
        dx,dy = abs(a[0]-b[0]), abs(a[1]-b[1])
        return max(dx,dy) + (sqrt(2)-1)*min(dx,dy)

    @staticmethod
    def _reconstruct(came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _los(self, hazard_grid, a, b):
        r0,c0=a; r1,c1=b; G=self.grid_size
        dr=abs(r1-r0); dc=abs(c1-c0)
        sr=1 if r0<r1 else -1; sc=1 if c0<c1 else -1
        err=dr-dc
        while True:
            if not(0<=r0<G and 0<=c0<G): return False
            if hazard_grid[r0,c0]>=self.obstacle_threshold: return False
            if r0==r1 and c0==c1: return True
            e2=2*err
            if e2>-dc: err-=dc; r0+=sr
            if e2<dr:  err+=dr; c0+=sc

    def _nearest_free(self, grid, pos):
        G=self.grid_size; r,c=pos
        if 0<=r<G and 0<=c<G and grid[r,c]<self.obstacle_threshold:
            return pos
        visited=set(); queue=[(r,c)]
        while queue:
            nr,nc=queue.pop(0)
            if(nr,nc) in visited: continue
            visited.add((nr,nc))
            if 0<=nr<G and 0<=nc<G:
                if grid[nr,nc]<self.obstacle_threshold: return(nr,nc)
                for dr,dc in[(-1,0),(1,0),(0,-1),(0,1)]:
                    queue.append((nr+dr,nc+dc))
        return None