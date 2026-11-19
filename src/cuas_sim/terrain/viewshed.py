"""Precomputed 4/3-Earth static viewsheds and vectorized DDA P2P LOS (SPEC §3.2)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cuas_sim.terrain.provider import TerrainProvider

EARTH_RADIUS_M: float = 6_371_000.0
K_REFRACTION: float = 4.0 / 3.0
TWO_K_RE: float = 2.0 * K_REFRACTION * EARTH_RADIUS_M


@dataclass
class ViewshedGrid:
    """Precomputed 2D minimum-visible-altitude grid (meters ASL) for one static site."""

    site_slot: int
    site_x: float
    site_y: float
    site_z: float
    mast_height_m: float
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    dx: float
    dy: float
    min_visible_alt: NDArray[np.float32]  # shape (nx, ny)

    def __post_init__(self) -> None:
        arr = np.ascontiguousarray(self.min_visible_alt, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected 2D ViewshedGrid (>=2x2), got {arr.shape}")
        self.min_visible_alt = arr
        self._nx: int = int(arr.shape[0])
        self._ny: int = int(arr.shape[1])
        self._inv_dx: float = 1.0 / float(self.dx)
        self._inv_dy: float = 1.0 / float(self.dy)

    def bounds(self) -> tuple[float, float, float, float]:
        """Return grid bounds (xmin, xmax, ymin, ymax)."""
        return (self.xmin, self.xmax, self.ymin, self.ymax)

    def min_visible_alt_at(
        self,
        x: float | ArrayLike,
        y: float | ArrayLike,
    ) -> float | NDArray[np.float64]:
        """O(1) bilinear interpolation of minimum visible altitude ASL (m)."""
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            nx1 = self._nx - 1
            ny1 = self._ny - 1
            u = (float(x) - self.xmin) * self._inv_dx
            v = (float(y) - self.ymin) * self._inv_dy

            if u <= 0.0:
                i = 0
                tx = 0.0
            elif u >= nx1:
                i = nx1 - 1
                tx = 1.0
            else:
                i = int(u)
                tx = u - i

            if v <= 0.0:
                j = 0
                ty = 0.0
            elif v >= ny1:
                j = ny1 - 1
                ty = 1.0
            else:
                j = int(v)
                ty = v - j

            g = self.min_visible_alt
            g00 = float(g[i, j])
            g10 = float(g[i + 1, j])
            g01 = float(g[i, j + 1])
            g11 = float(g[i + 1, j + 1])
            omx = 1.0 - tx
            omy = 1.0 - ty
            return omx * (omy * g00 + ty * g01) + tx * (omy * g10 + ty * g11)

        xa, ya = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
        )
        u = np.clip((xa - self.xmin) * self._inv_dx, 0.0, float(self._nx - 1))
        v = np.clip((ya - self.ymin) * self._inv_dy, 0.0, float(self._ny - 1))
        i = np.minimum(u.astype(np.intp), self._nx - 2)
        j = np.minimum(v.astype(np.intp), self._ny - 2)
        tx = u - i
        ty = v - j
        omx = 1.0 - tx
        omy = 1.0 - ty
        g = self.min_visible_alt
        out = (
            omx * omy * g[i, j]
            + tx * omy * g[i + 1, j]
            + omx * ty * g[i, j + 1]
            + tx * ty * g[i + 1, j + 1]
        )
        return np.asarray(out, dtype=np.float64)

    def visible(
        self,
        x: float | ArrayLike,
        y: float | ArrayLike,
        z: float | ArrayLike,
    ) -> bool | NDArray[np.bool_]:
        """Return True iff target at (x, y, z) is at or above min_visible_alt(x, y)."""
        if np.ndim(x) == 0 and np.ndim(y) == 0 and np.ndim(z) == 0:
            return bool(float(z) >= float(self.min_visible_alt_at(float(x), float(y))))
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        alt = self.min_visible_alt_at(xa, ya)
        return np.asarray(za >= alt, dtype=np.bool_)


def _viewshed_cache_path(
    cache_dir: Path,
    terrain_hash: str,
    site_x: float,
    site_y: float,
    mast_height_m: float,
    grid_res_m: float,
) -> Path:
    key = [
        terrain_hash,
        round(float(site_x), 2),
        round(float(site_y), 2),
        round(float(mast_height_m), 2),
        round(float(grid_res_m), 2),
    ]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"viewshed_{digest}.npz"


def compute_viewshed(
    terrain: TerrainProvider,
    site_x: float,
    site_y: float,
    mast_height_m: float,
    grid_res_m: float = 25.0,
    cache_dir: Path | str | None = None,
    site_slot: int = -1,
) -> ViewshedGrid:
    """Compute (or load cached) 4/3-Earth viewshed grid min_visible_alt[nx, ny]."""
    if grid_res_m <= 0.0:
        raise ValueError(f"grid_res_m must be > 0, got {grid_res_m}")

    sx = float(site_x)
    sy = float(site_y)
    mast = float(mast_height_m)
    res = float(grid_res_m)

    xmin, xmax, ymin, ymax = terrain.bounds()
    nx = max(2, int(round((xmax - xmin) / res)) + 1)
    ny = max(2, int(round((ymax - ymin) / res)) + 1)
    dx = (xmax - xmin) / float(nx - 1)
    dy = (ymax - ymin) / float(ny - 1)
    site_z = float(terrain.elevation(sx, sy)) + mast

    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cache_path = _viewshed_cache_path(cdir, terrain.terrain_hash(), sx, sy, mast, res)
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as data:
                arr = data["min_visible_alt"].astype(np.float32)
                if arr.shape == (nx, ny):
                    return ViewshedGrid(
                        site_slot=int(site_slot),
                        site_x=sx,
                        site_y=sy,
                        site_z=site_z,
                        mast_height_m=mast,
                        xmin=xmin,
                        xmax=xmax,
                        ymin=ymin,
                        ymax=ymax,
                        dx=dx,
                        dy=dy,
                        min_visible_alt=arr,
                    )

    xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
    ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    xf = xx.ravel()
    yf = yy.ravel()
    z_ground = terrain.elevation_array(xf, yf)

    n_cells = xf.shape[0]
    min_vis = np.empty(n_cells, dtype=np.float32)
    chunk_size = 2048
    step_limit = min(res, 25.0)

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        xc = xf[start:end]
        yc = yf[start:end]
        zg = z_ground[start:end]

        dx_c = xc - sx
        dy_c = yc - sy
        d_c = np.hypot(dx_c, dy_c)
        max_d = float(np.max(d_c))
        if max_d <= 1e-6:
            min_vis[start:end] = zg.astype(np.float32)
            continue

        n_samples = max(16, min(512, int(math.ceil(max_d / step_limit))))
        s = np.linspace(1.0 / n_samples, 1.0, n_samples, endpoint=False, dtype=np.float64)

        ray_x = sx + dx_c[:, None] * s[None, :]
        ray_y = sy + dy_c[:, None] * s[None, :]
        h_sample = terrain.elevation_array(ray_x, ray_y)
        d_sample = d_c[:, None] * s[None, :]
        h_eff = h_sample - (d_sample * d_sample) / TWO_K_RE

        req_eff = site_z + (h_eff - site_z) / s[None, :]
        max_req_eff = np.max(req_eff, axis=1)
        vis_c = max_req_eff + (d_c * d_c) / TWO_K_RE
        vis_c = np.where(d_c > 1e-6, vis_c, zg)
        vis_c = np.maximum(vis_c, zg)
        min_vis[start:end] = vis_c.astype(np.float32)

    grid_arr = min_vis.reshape((nx, ny))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".viewshed_",
            suffix=".npz",
            dir=str(cache_path.parent),
        )
        os.close(fd)
        try:
            np.savez_compressed(tmp_name, min_visible_alt=grid_arr)
            os.replace(tmp_name, cache_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    return ViewshedGrid(
        site_slot=int(site_slot),
        site_x=sx,
        site_y=sy,
        site_z=site_z,
        mast_height_m=mast,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        dx=dx,
        dy=dy,
        min_visible_alt=grid_arr,
    )


class ViewshedSet:
    """Collection of precomputed static ViewshedGrids indexed by site slot."""

    def __init__(self, grids: dict[int, ViewshedGrid]) -> None:
        self.grids: dict[int, ViewshedGrid] = dict(grids)

    @classmethod
    def from_sites(
        cls,
        terrain: TerrainProvider,
        sites: list[tuple[int, float, float, float]],
        grid_res_m: float = 25.0,
        cache_dir: Path | str | None = None,
    ) -> ViewshedSet:
        """Compile viewshed grids for a list of (site_slot, site_x, site_y, mast_height_m)."""
        grids: dict[int, ViewshedGrid] = {}
        for site_slot, sx, sy, mast_h in sites:
            grids[int(site_slot)] = compute_viewshed(
                terrain=terrain,
                site_x=sx,
                site_y=sy,
                mast_height_m=mast_h,
                grid_res_m=grid_res_m,
                cache_dir=cache_dir,
                site_slot=int(site_slot),
            )
        return cls(grids)

    def min_visible_alt_at(
        self,
        site_slot: int,
        x: float | ArrayLike,
        y: float | ArrayLike,
    ) -> float | NDArray[np.float64]:
        """Return minimum visible altitude ASL (m) from site_slot at (x, y)."""
        return self.grids[int(site_slot)].min_visible_alt_at(x, y)

    def visible(
        self,
        site_slot: int,
        x: float | ArrayLike,
        y: float | ArrayLike,
        z: float | ArrayLike,
    ) -> bool | NDArray[np.bool_]:
        """O(1) bilinear visibility check z >= min_visible_alt(x, y) for site_slot."""
        return self.grids[int(site_slot)].visible(x, y, z)

    def to_serializable(self) -> dict[str, Any]:
        """Serialize viewshed grids into compact JSON-ready metadata for meta.json."""
        sites_payload: list[dict[str, Any]] = []
        for slot in sorted(self.grids):
            g = self.grids[slot]
            raw = np.ascontiguousarray(g.min_visible_alt, dtype=np.float32).tobytes()
            sites_payload.append(
                {
                    "site_slot": int(slot),
                    "site_x": float(g.site_x),
                    "site_y": float(g.site_y),
                    "site_z": float(g.site_z),
                    "mast_height_m": float(g.mast_height_m),
                    "nx": int(g.min_visible_alt.shape[0]),
                    "ny": int(g.min_visible_alt.shape[1]),
                    "xmin": float(g.xmin),
                    "xmax": float(g.xmax),
                    "ymin": float(g.ymin),
                    "ymax": float(g.ymax),
                    "dx": float(g.dx),
                    "dy": float(g.dy),
                    "min_visible_alt_b64": base64.b64encode(raw).decode("ascii"),
                }
            )
        return {"sites": sites_payload}


def los_dda(
    terrain: TerrainProvider,
    p0: ArrayLike,
    p1: ArrayLike,
    step_m: float = 15.0,
) -> NDArray[np.bool_] | bool:
    """Vectorized 2D heightfield DDA peer-to-peer line-of-sight check.

    Supports either a single pair `(3,)` / `(3,)` -> `bool`, or batched `(N, 3)` -> `(N,)` bool.
    """
    if step_m <= 0.0:
        raise ValueError(f"step_m must be > 0, got {step_m}")

    a0 = np.asarray(p0, dtype=np.float64)
    a1 = np.asarray(p1, dtype=np.float64)
    single = a0.ndim == 1 and a1.ndim == 1
    if a0.ndim == 1:
        a0 = a0[None, :]
    if a1.ndim == 1:
        a1 = a1[None, :]
    a0, a1 = np.broadcast_arrays(a0, a1)
    if a0.ndim != 2 or a0.shape[1] != 3:
        raise ValueError(f"Expected (3,) or (N, 3) points, got {a0.shape} and {a1.shape}")

    n_pairs = a0.shape[0]
    if n_pairs == 0:
        return np.zeros(0, dtype=np.bool_)

    # Endpoints must not be buried beneath the terrain surface
    z0_ground = terrain.elevation_array(a0[:, 0], a0[:, 1])
    z1_ground = terrain.elevation_array(a1[:, 0], a1[:, 1])
    clear = (a0[:, 2] >= z0_ground - 1e-3) & (a1[:, 2] >= z1_ground - 1e-3)

    d_xy = np.hypot(a1[:, 0] - a0[:, 0], a1[:, 1] - a0[:, 1])
    max_d = float(np.max(d_xy))
    if max_d > 1e-6:
        n_steps = max(2, int(math.ceil(max_d / float(step_m))))
        s = np.linspace(0.0, 1.0, n_steps + 2, dtype=np.float64)[1:-1]  # strictly interior
        px = a0[:, 0:1] + (a1[:, 0:1] - a0[:, 0:1]) * s[None, :]
        py = a0[:, 1:2] + (a1[:, 1:2] - a0[:, 1:2]) * s[None, :]
        pz = a0[:, 2:3] + (a1[:, 2:3] - a0[:, 2:3]) * s[None, :]
        terrain_z = terrain.elevation_array(px, py)
        interior_clear = np.all(pz >= terrain_z - 1e-6, axis=1)
        clear = clear & interior_clear

    if single:
        return bool(clear[0])
    return np.asarray(clear, dtype=np.bool_)
