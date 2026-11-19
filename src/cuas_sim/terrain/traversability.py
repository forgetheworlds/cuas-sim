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


def world_to_cell(terrain, x: float, y: float) -> tuple[int, int]:
    """Nearest grid node (the same nodes A* plans over and the UGV impassable mask tests)."""
    ix = int(np.clip(np.rint((x - terrain.x0) / terrain.res), 0, terrain.nx - 1))
    iy = int(np.clip(np.rint((y - terrain.y0) / terrain.res), 0, terrain.ny - 1))
    return ix, iy


def nearest_passable(cost: np.ndarray, cell: tuple[int, int], max_r: int = 6) -> tuple[int, int]:
    if np.isfinite(cost[cell]):
        return cell
    for r in range(1, max_r + 1):
        best = None
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                c = (cell[0] + dx, cell[1] + dy)
                if 0 <= c[0] < cost.shape[0] and 0 <= c[1] < cost.shape[1] and np.isfinite(cost[c]):
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, c)
        if best is not None:
            return best[1]
    return cell


def inflate_impassable(cost: np.ndarray, cells: int = 1) -> np.ndarray:
    """Configuration-space inflation: also mark nodes within ``cells`` of an impassable node as impassable, so
    a
    vehicle tracking the chord between route nodes keeps >= one cell of clearance from the masked terrain."""
    if cells <= 0:
        return cost
    blocked = ndimage.binary_dilation(~np.isfinite(cost), iterations=cells, structure=np.ones((3, 3), bool))
    out = cost.copy()
    out[blocked] = np.inf
    return out


def plan_route(
    terrain, cost: np.ndarray, start_xy, goal_xy, clearance_cells: int = 1
) -> list[tuple[float, float]]:
    """2D A* macro route in world coordinates (grid-node centres), start/goal snapped to passable nodes.

    Plans on the inflated grid first (clearance); falls back to the raw grid if inflation disconnects the
    route."""
    cells: list[tuple[int, int]] = []
    for c in ([inflate_impassable(cost, clearance_cells)] if clearance_cells > 0 else []) + [cost]:
        s = nearest_passable(c, world_to_cell(terrain, *start_xy))
        g = nearest_passable(c, world_to_cell(terrain, *goal_xy))
        cells = astar(c, s, g)
        if cells:
            break
    return [(terrain.x0 + ix * terrain.res, terrain.y0 + iy * terrain.res) for ix, iy in cells]
