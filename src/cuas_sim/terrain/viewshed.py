"""Precomputed static viewshed grids ``min_visible_alt[nx, ny]`` (SPEC §3.2).

For each grid cell we compute the minimum target altitude (m ASL) that has line of sight to a
sensor eye at ``terrain(site) + mast``, using the 4/3-Earth effective radius model: every
point's effective height is reduced by d^2 / (2 k R_e).  This reproduces the radio horizon
R_h ~= 4.12 (sqrt(h_t) + sqrt(h_r)) km over flat terrain.
"""

from __future__ import annotations

import numpy as np

R_EARTH_M = 6_371_000.0
K_FACTOR = 4.0 / 3.0


def curvature_drop(d_m, k: float = K_FACTOR):
    return np.asarray(d_m, dtype=float) ** 2 / (2.0 * k * R_EARTH_M)


def radio_horizon_m(h_sensor_m: float, h_target_m: float) -> float:
    """R_h ~= 4.12 (sqrt(h_t) + sqrt(h_r)) km (heights in m)."""
    return 4120.0 * (np.sqrt(max(h_sensor_m, 0.0)) + np.sqrt(max(h_target_m, 0.0)))


def compute_min_visible_alt(
    terrain, site_xy, mast_height_m: float, n_samples: int | None = None, k: float = K_FACTOR
) -> np.ndarray:
    xs, ys = terrain.grid_coords()
    sx, sy = float(site_xy[0]), float(site_xy[1])
    z_eye = terrain.elevation(sx, sy) + mast_height_m
    x0, y0, x1, y1 = terrain.bounds()
    diag = float(np.hypot(x1 - x0, y1 - y0))
    if n_samples is None:
        n_samples = int(np.clip(diag / (0.8 * terrain.res), 24, 160))
    s = (np.arange(1, n_samples + 1) / (n_samples + 1))[None, :]  # (1, K) fractions in (0,1)
    out = np.empty((terrain.nx, terrain.ny), dtype=np.float32)
    for ix in range(terrain.nx):  # row-chunked to bound memory; one-time map-load cost
        cx = np.full(terrain.ny, xs[ix])
        dx = cx - sx
        dy = ys - sy
        D = np.hypot(dx, dy)
        px = sx + dx[:, None] * s
        py = sy + dy[:, None] * s
        h = terrain.elevation(px, py) - curvature_drop(D[:, None] * s, k)
        need = z_eye + (h - z_eye) / s  # required effective target height for each sample
        need_eff = need.max(axis=1)
        zt = need_eff + curvature_drop(D, k)
        ground = terrain.z[ix, :]
        out[ix, :] = np.maximum(zt, ground)
    return out


class ViewshedGrid:
    """O(1) bilinear lookup: visible iff z >= min_visible_alt(x, y)."""

    def __init__(
        self, terrain, site_xy, mast_height_m: float, grid: np.ndarray | None = None, occluders=None
    ):
        self.terrain = terrain
        self.site_xy = (float(site_xy[0]), float(site_xy[1]))
        self.mast_height_m = float(mast_height_m)
        self.grid = (
            grid if grid is not None else compute_min_visible_alt(terrain, site_xy, mast_height_m)
        ).astype(np.float64)
        if occluders is not None and grid is None:
            # M5: structures / berms / blast walls of an installation mask the sensor (InstallationLayout)
            xs, ys = terrain.grid_coords()
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            eye = (
                self.site_xy[0],
                self.site_xy[1],
                float(terrain.elevation(*self.site_xy)) + self.mast_height_m,
            )
            self.grid = np.maximum(self.grid, occluders.occlusion_min_alt(terrain, eye, X, Y))

    def min_alt(self, x, y):
        return self.terrain._bilinear(self.grid, x, y)

    def visible(self, x, y, z):
        return np.asarray(z) >= self.min_alt(x, y)
