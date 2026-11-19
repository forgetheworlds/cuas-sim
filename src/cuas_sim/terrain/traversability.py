"""Traversability grids (UGV hook, activated in M4): Sobel slope, climb-limit cost, 2D A*."""

from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

CLIMB_LIMIT_DEG = {"wheeled": 25.0, "tracked": 35.0}


def slope_deg(terrain) -> np.ndarray:
    gx = ndimage.sobel(terrain.z, axis=0) / (8.0 * terrain.res)
    gy = ndimage.sobel(terrain.z, axis=1) / (8.0 * terrain.res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def cost_grid(terrain, kind: str = "wheeled") -> np.ndarray:
    s = slope_deg(terrain)
    lim = CLIMB_LIMIT_DEG[kind]
    cost = 1.0 + (s / lim) ** 2
    cost[s > lim] = np.inf
    return cost.astype(np.float32)


def astar(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    """8-connected A* over a cost grid (inf = impassable). Returns list of (ix, iy) or []."""
    nx, ny = cost.shape
    openh: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g = {start: 0.0}
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while openh:
        _, gc, cur = heapq.heappop(openh)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if gc > g.get(cur, np.inf):
            continue
        for dx, dy in moves:
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < nx and 0 <= nb[1] < ny) or not np.isfinite(cost[nb]):
                continue
            ng = gc + float(np.hypot(dx, dy)) * 0.5 * (cost[cur] + cost[nb])
            if ng < g.get(nb, np.inf):
                g[nb] = ng
                came[nb] = cur
                h = float(np.hypot(goal[0] - nb[0], goal[1] - nb[1]))
                heapq.heappush(openh, (ng + h, ng, nb))
    return []
