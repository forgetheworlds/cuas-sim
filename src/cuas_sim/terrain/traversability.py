"""Precomputed terrain slope, UGV traversability cost grid, and 2D A* routing (SPEC §3.2)."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import sobel

from cuas_sim.terrain.provider import TerrainProvider


@dataclass
class TraversabilityGrid:
    """Precomputed slope and wheeled/tracked UGV traversal cost grids `(nx, ny)`."""

    slope_deg: NDArray[np.float32]
    cost_wheeled: NDArray[np.float32]
    cost_tracked: NDArray[np.float32]
    bounds: tuple[float, float, float, float]
    grid_res_m: float

    def __post_init__(self) -> None:
        self.slope_deg = np.ascontiguousarray(self.slope_deg, dtype=np.float32)
        self.cost_wheeled = np.ascontiguousarray(self.cost_wheeled, dtype=np.float32)
        self.cost_tracked = np.ascontiguousarray(self.cost_tracked, dtype=np.float32)
        if self.slope_deg.ndim != 2 or self.slope_deg.shape[0] < 2 or self.slope_deg.shape[1] < 2:
            raise ValueError(f"Expected 2D traversability grid >= 2x2, got {self.slope_deg.shape}")
        if (
            self.cost_wheeled.shape != self.slope_deg.shape
            or self.cost_tracked.shape != self.slope_deg.shape
        ):
            raise ValueError("Traversability grid layer shapes must match")
        self._nx, self._ny = self.slope_deg.shape
        xmin, xmax, ymin, ymax = (float(v) for v in self.bounds)
        self.dx: float = (xmax - xmin) / float(self._nx - 1)
        self.dy: float = (ymax - ymin) / float(self._ny - 1)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Clamp world ENU (x, y) to nearest grid cell index (i, j)."""
        xmin, _, ymin, _ = self.bounds
        i = int(round((float(x) - xmin) / self.dx))
        j = int(round((float(y) - ymin) / self.dy))
        i = max(0, min(self._nx - 1, i))
        j = max(0, min(self._ny - 1, j))
        return i, j

    def cell_to_world(self, i: int, j: int) -> tuple[float, float]:
        """Convert grid cell index (i, j) to world ENU (x, y)."""
        xmin, _, ymin, _ = self.bounds
        return (xmin + float(i) * self.dx, ymin + float(j) * self.dy)

    def cost_at(self, x: float, y: float, tracked: bool = False) -> float:
        """O(1) cell cost lookup at (x, y) (np.inf if impassable)."""
        i, j = self.world_to_cell(x, y)
        grid = self.cost_tracked if tracked else self.cost_wheeled
        return float(grid[i, j])

    def slope_at(self, x: float, y: float) -> float:
        """O(1) terrain slope lookup in degrees at (x, y)."""
        i, j = self.world_to_cell(x, y)
        return float(self.slope_deg[i, j])


def compute_traversability(
    terrain: TerrainProvider,
    grid_res_m: float = 25.0,
    max_wheeled_slope_deg: float = 20.0,
    max_tracked_slope_deg: float = 35.0,
) -> TraversabilityGrid:
    """Compute Sobel slope and wheeled/tracked cost grids over terrain.bounds()."""
    if grid_res_m <= 0.0:
        raise ValueError(f"grid_res_m must be > 0, got {grid_res_m}")

    xmin, xmax, ymin, ymax = terrain.bounds()
    nx = max(2, int(round((xmax - xmin) / float(grid_res_m))) + 1)
    ny = max(2, int(round((ymax - ymin) / float(grid_res_m))) + 1)
    dx = (xmax - xmin) / float(nx - 1)
    dy = (ymax - ymin) / float(ny - 1)

    xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
    ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    z = terrain.elevation_array(xx, yy)

    # scipy.ndimage.sobel sums [1, 2, 1] * [-1, 0, +1] -> weight scale 8
    dz_dx = sobel(z, axis=0, mode="nearest") / (8.0 * dx)
    dz_dy = sobel(z, axis=1, mode="nearest") / (8.0 * dy)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

    w_lim = max(float(max_wheeled_slope_deg), 1e-6)
    t_lim = max(float(max_tracked_slope_deg), 1e-6)

    cost_wheeled = np.where(
        slope_deg <= float(max_wheeled_slope_deg),
        1.0 + 2.0 * (slope_deg / w_lim) ** 2,
        np.inf,
    ).astype(np.float32)

    cost_tracked = np.where(
        slope_deg <= float(max_tracked_slope_deg),
        1.0 + 2.0 * (slope_deg / t_lim) ** 2,
        np.inf,
    ).astype(np.float32)

    return TraversabilityGrid(
        slope_deg=slope_deg,
        cost_wheeled=cost_wheeled,
        cost_tracked=cost_tracked,
        bounds=(xmin, xmax, ymin, ymax),
        grid_res_m=float(grid_res_m),
    )


def astar_route(
    grid: TraversabilityGrid,
    start_xy: tuple[float, float] | ArrayLike,
    goal_xy: tuple[float, float] | ArrayLike,
    tracked: bool = False,
) -> NDArray[np.float64]:
    """Compute a minimum-cost 8-connected 2D A* route in ENU meters.

    Returns an array of shape (K, 2) from `start_xy` to `goal_xy`.
    Raises `ValueError` if start/goal are impassable or disconnected.
    """
    sx, sy = float(start_xy[0]), float(start_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])

    si, sj = grid.world_to_cell(sx, sy)
    gi, gj = grid.world_to_cell(gx, gy)

    cost_map = grid.cost_tracked if tracked else grid.cost_wheeled
    if not np.isfinite(cost_map[si, sj]):
        raise ValueError(f"Start cell ({si}, {sj}) at ({sx}, {sy}) is impassable")
    if not np.isfinite(cost_map[gi, gj]):
        raise ValueError(f"Goal cell ({gi}, {gj}) at ({gx}, {gy}) is impassable")

    if si == gi and sj == gj:
        return np.array([[sx, sy], [gx, gy]], dtype=np.float64)

    nx, ny = cost_map.shape
    dx = grid.dx
    dy = grid.dy
    d_diag = math.hypot(dx, dy)

    neighbors: tuple[tuple[int, int, float], ...] = (
        (1, 0, dx),
        (-1, 0, dx),
        (0, 1, dy),
        (0, -1, dy),
        (1, 1, d_diag),
        (1, -1, d_diag),
        (-1, 1, d_diag),
        (-1, -1, d_diag),
    )

    cost_flat = cost_map.ravel()
    total_nodes = nx * ny
    start_idx = si * ny + sj
    goal_idx = gi * ny + gj

    g_score = np.full(total_nodes, np.inf, dtype=np.float64)
    came_from = np.full(total_nodes, -1, dtype=np.int32)
    closed = np.zeros(total_nodes, dtype=np.bool_)

    g_score[start_idx] = 0.0
    h0 = math.hypot((gi - si) * dx, (gj - sj) * dy)
    open_heap: list[tuple[float, int]] = [(h0, start_idx)]

    found = False
    while open_heap:
        _, curr = heapq.heappop(open_heap)
        if closed[curr]:
            continue
        if curr == goal_idx:
            found = True
            break
        closed[curr] = True

        ci, cj = divmod(curr, ny)
        c_cost = float(cost_flat[curr])
        g_curr = float(g_score[curr])

        for di, dj, step_dist in neighbors:
            ni = ci + di
            nj = cj + dj
            if ni < 0 or ni >= nx or nj < 0 or nj >= ny:
                continue
            nidx = ni * ny + nj
            if closed[nidx]:
                continue
            n_cost = float(cost_flat[nidx])
            if not math.isfinite(n_cost):
                continue

            # Prevent diagonal corner-cutting across impassable cells
            if di != 0 and dj != 0 and (
                not math.isfinite(float(cost_flat[(ci + di) * ny + cj]))
                or not math.isfinite(float(cost_flat[ci * ny + (cj + dj)]))
            ):
                continue

            tentative_g = g_curr + step_dist * 0.5 * (c_cost + n_cost)
            if tentative_g < float(g_score[nidx]):
                g_score[nidx] = tentative_g
                came_from[nidx] = curr
                h = math.hypot((gi - ni) * dx, (gj - nj) * dy)
                heapq.heappush(open_heap, (tentative_g + h, nidx))

    if not found:
        raise ValueError(f"No traversable A* route from ({sx}, {sy}) to ({gx}, {gy})")

    cell_path: list[tuple[int, int]] = []
    cur = goal_idx
    while cur != -1:
        cell_path.append(divmod(cur, ny))
        cur = int(came_from[cur])
    cell_path.reverse()

    world_pts: list[tuple[float, float]] = [grid.cell_to_world(i, j) for i, j in cell_path]
    world_pts[0] = (sx, sy)
    world_pts[-1] = (gx, gy)

    # Prune strictly collinear interior points for compact waypoint lists
    if len(world_pts) <= 2:
        return np.asarray(world_pts, dtype=np.float64)

    pruned: list[tuple[float, float]] = [world_pts[0]]
    for k in range(1, len(world_pts) - 1):
        ax, ay = pruned[-1]
        bx, by = world_pts[k]
        cx, cy = world_pts[k + 1]
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(cross) > 1e-6:
            pruned.append((bx, by))
    pruned.append(world_pts[-1])
    return np.asarray(pruned, dtype=np.float64)
