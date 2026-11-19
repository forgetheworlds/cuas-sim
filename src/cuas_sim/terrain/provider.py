"""Unified TerrainProvider protocol, grid interpolation, parametric mountain, and GeoTIFF loader.

Implements SPEC §3.1:
- TerrainProvider protocol (`elevation`, `elevation_array`, `surface_normal`, `bounds`,
  `heightmap_f32`, `terrain_hash`).
- GridTerrain: fast vectorized NumPy bilinear interpolation + exact analytical bilinear normal.
- ParametricMountainTerrain: mountain ridge + meander + valley flanks + seeded multi-octave
  fractal relief via `scipy.ndimage.map_coordinates`.
- GeoTiffTerrain: lazy-import `rasterio` loader documenting 30 m DSM vs. 20-80 m AGL caveat.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import map_coordinates

from cuas_sim.command.schemas import TerrainConfig


class TerrainProvider(Protocol):
    """Unified terrain elevation, surface normal, and bounds query interface."""

    def elevation(self, x: float, y: float) -> float: ...

    def elevation_array(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]: ...

    def surface_normal(self, x: float, y: float) -> NDArray[np.float64]: ...

    def bounds(self) -> tuple[float, float, float, float]: ...

    def heightmap_f32(self) -> tuple[NDArray[np.float32], dict[str, Any]]: ...

    def terrain_hash(self) -> str: ...


class GridTerrain:
    """Fast uniform-grid terrain with inline bilinear interpolation and analytical normals."""

    def __init__(
        self,
        elevations_m: NDArray[np.floating[Any]],
        bounds_xy_m: tuple[float, float, float, float],
    ) -> None:
        z = np.ascontiguousarray(elevations_m, dtype=np.float64)
        if z.ndim != 2:
            raise ValueError(f"Expected 2D heightmap array (nx, ny), got shape {z.shape}")
        nx, ny = z.shape
        if nx < 2 or ny < 2:
            raise ValueError(f"GridTerrain requires at least 2x2 samples, got {z.shape}")
        if not np.all(np.isfinite(z)):
            raise ValueError("GridTerrain elevations must be finite")

        xmin, xmax, ymin, ymax = (float(v) for v in bounds_xy_m)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid terrain bounds {bounds_xy_m}")

        self._z: NDArray[np.float64] = z
        self._z_flat: NDArray[np.float64] = z.ravel()
        self._z_mv: memoryview = memoryview(self._z_flat)
        self._z_f32: NDArray[np.float32] = np.ascontiguousarray(z, dtype=np.float32)
        self._nx: int = int(nx)
        self._ny: int = int(ny)
        self._xmin: float = xmin
        self._xmax: float = xmax
        self._ymin: float = ymin
        self._ymax: float = ymax
        self._dx: float = (xmax - xmin) / float(nx - 1)
        self._dy: float = (ymax - ymin) / float(ny - 1)
        self._inv_dx: float = 1.0 / self._dx
        self._inv_dy: float = 1.0 / self._dy

        header = struct.pack("<II4d", self._nx, self._ny, xmin, xmax, ymin, ymax)
        hasher = hashlib.sha256()
        hasher.update(header)
        hasher.update(self._z_f32.tobytes())
        self._hash: str = hasher.hexdigest()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_z_mv", None)
        state.pop("_z_flat", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._z_flat = self._z.ravel()
        self._z_mv = memoryview(self._z_flat)

    def _cell_indices_scalar(self, x: float, y: float) -> tuple[int, int, float, float]:
        nx1 = self._nx - 1
        ny1 = self._ny - 1
        u = (float(x) - self._xmin) * self._inv_dx
        v = (float(y) - self._ymin) * self._inv_dy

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

        return i, j, tx, ty

    def elevation(self, x: float, y: float) -> float:
        """Return bilinearly interpolated terrain elevation ASL (m) at scalar (x, y)."""
        nx1 = self._nx - 1
        ny1 = self._ny - 1
        u = (float(x) - self._xmin) * self._inv_dx
        v = (float(y) - self._ymin) * self._inv_dy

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

        ny = self._ny
        base = i * ny + j
        mv = self._z_mv
        z00 = mv[base]
        z10 = mv[base + ny]
        z01 = mv[base + 1]
        z11 = mv[base + ny + 1]
        omx = 1.0 - tx
        omy = 1.0 - ty
        return omx * (omy * z00 + ty * z01) + tx * (omy * z10 + ty * z11)

    def elevation_array(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
        """Vectorized bilinear interpolation over arbitrary broadcastable (x, y) arrays."""
        if (
            isinstance(x, np.ndarray)
            and isinstance(y, np.ndarray)
            and x.ndim == 1
            and y.ndim == 1
            and x.shape[0] == y.shape[0]
            and x.shape[0] <= 32
        ):
            n = x.shape[0]
            if n == 0:
                return np.empty(0, dtype=np.float64)
            xl = x.tolist()
            yl = y.tolist()
            nx1 = self._nx - 1
            ny1 = self._ny - 1
            nx2 = nx1 - 1
            ny2 = ny1 - 1
            ny = self._ny
            xmin = self._xmin
            ymin = self._ymin
            inv_dx = self._inv_dx
            inv_dy = self._inv_dy
            mv = self._z_mv
            out_list: list[float] = []
            append = out_list.append
            for xk, yk in zip(xl, yl, strict=True):
                u = (float(xk) - xmin) * inv_dx
                v = (float(yk) - ymin) * inv_dy
                if u <= 0.0:
                    i = 0
                    tx = 0.0
                elif u >= nx1:
                    i = nx2
                    tx = 1.0
                else:
                    i = int(u)
                    tx = u - i
                if v <= 0.0:
                    j = 0
                    ty = 0.0
                elif v >= ny1:
                    j = ny2
                    ty = 1.0
                else:
                    j = int(v)
                    ty = v - j
                base = i * ny + j
                z00 = mv[base]
                z10 = mv[base + ny]
                z01 = mv[base + 1]
                z11 = mv[base + ny + 1]
                omy = 1.0 - ty
                append((1.0 - tx) * (omy * z00 + ty * z01) + tx * (omy * z10 + ty * z11))
            return np.array(out_list, dtype=np.float64)

        if (
            isinstance(x, np.ndarray)
            and isinstance(y, np.ndarray)
            and x.shape == y.shape
            and x.dtype == np.float64
            and y.dtype == np.float64
        ):
            xa, ya = x, y
        else:
            xa, ya = np.broadcast_arrays(
                np.asarray(x, dtype=np.float64),
                np.asarray(y, dtype=np.float64),
            )
        nx = self._nx
        ny = self._ny
        u = (xa - self._xmin) * self._inv_dx
        v = (ya - self._ymin) * self._inv_dy
        np.clip(u, 0.0, float(nx - 1), out=u)
        np.clip(v, 0.0, float(ny - 1), out=v)
        i = u.astype(np.intp)
        j = v.astype(np.intp)
        np.minimum(i, nx - 2, out=i)
        np.minimum(j, ny - 2, out=j)
        tx = u - i
        ty = v - j
        omx = 1.0 - tx
        omy = 1.0 - ty
        base = i * ny + j
        zf = self._z_flat
        z00 = zf[base]
        z10 = zf[base + ny]
        z01 = zf[base + 1]
        z11 = zf[base + ny + 1]
        return omx * (omy * z00 + ty * z01) + tx * (omy * z10 + ty * z11)

    def surface_normal(self, x: float, y: float) -> NDArray[np.float64]:
        """Return exact analytical unit ENU upward surface normal of the bilinear patch."""
        i, j, tx, ty = self._cell_indices_scalar(x, y)
        ny = self._ny
        base = i * ny + j
        mv = self._z_mv
        z00 = mv[base]
        z10 = mv[base + ny]
        z01 = mv[base + 1]
        z11 = mv[base + ny + 1]

        dz_dx = ((1.0 - ty) * (z10 - z00) + ty * (z11 - z01)) * self._inv_dx
        dz_dy = ((1.0 - tx) * (z01 - z00) + tx * (z11 - z10)) * self._inv_dy
        inv_norm = 1.0 / math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
        return np.array([-dz_dx * inv_norm, -dz_dy * inv_norm, inv_norm], dtype=np.float64)

    def bounds(self) -> tuple[float, float, float, float]:
        """Return terrain domain bounds (xmin, xmax, ymin, ymax) in ENU meters."""
        return (self._xmin, self._xmax, self._ymin, self._ymax)

    def heightmap_f32(self) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Return (float32 heightmap array (nx, ny), metadata dict)."""
        meta: dict[str, Any] = {
            "nx": self._nx,
            "ny": self._ny,
            "xmin": self._xmin,
            "xmax": self._xmax,
            "ymin": self._ymin,
            "ymax": self._ymax,
            "dx": self._dx,
            "dy": self._dy,
        }
        return self._z_f32.copy(), meta

    def terrain_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of terrain grid and bounds."""
        return self._hash


class ParametricMountainTerrain(GridTerrain):
    """Parametric mountain ridge + valley flanks + seeded multi-octave fractal relief."""

    def __init__(self, cfg: TerrainConfig) -> None:
        self.cfg = cfg
        xmin, xmax, ymin, ymax = (float(v) for v in cfg.bounds_xy_m)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid bounds_xy_m: {cfg.bounds_xy_m}")

        res = float(cfg.grid_res_m)
        nx = max(2, int(round((xmax - xmin) / res)) + 1)
        ny = max(2, int(round((ymax - ymin) / res)) + 1)

        xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
        ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")

        lx = max(xmax - xmin, 1.0)
        ly = max(ymax - ymin, 1.0)

        # Ridge crest with gentle sinusoidal meander along North-South axis
        meander = 0.12 * cfg.valley_width_m * np.sin(2.0 * np.pi * yy / ly)
        dx_ridge = xx - (cfg.ridge_x_m + meander)
        ridge_sigma = max(150.0, 0.45 * cfg.valley_width_m)
        z_ridge = cfg.ridge_height_m * np.exp(-0.5 * (dx_ridge / ridge_sigma) ** 2)

        # Smooth flanking valley walls rising outside |y| > valley_width_m / 2
        smooth_k = 120.0
        dy_excess = np.abs(yy) - 0.5 * cfg.valley_width_m
        dy_excess_0 = -0.5 * cfg.valley_width_m
        wall_dist = 0.5 * (dy_excess + np.sqrt(dy_excess * dy_excess + smooth_k * smooth_k))
        wall_dist_0 = 0.5 * (
            dy_excess_0 + math.sqrt(dy_excess_0 * dy_excess_0 + smooth_k * smooth_k)
        )
        z_walls = cfg.flank_slope * np.maximum(0.0, wall_dist - wall_dist_0)

        # Multi-octave fractal relief via map_coordinates on seeded coarse grids
        z_rough = np.zeros_like(xx)
        if cfg.roughness_m > 0.0:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(cfg.terrain_seed)))
            ix_norm = np.linspace(0.0, 1.0, nx, dtype=np.float64)
            iy_norm = np.linspace(0.0, 1.0, ny, dtype=np.float64)
            amp = 1.0
            for oct_idx in range(4):
                wavelength = max(res * 3.0, 1600.0 / (2**oct_idx))
                gx = max(4, int(math.ceil(lx / wavelength)) + 2)
                gy = max(4, int(math.ceil(ly / wavelength)) + 2)
                coarse = rng.standard_normal((gx, gy))
                cx = ix_norm * float(gx - 1)
                cy = iy_norm * float(gy - 1)
                grid_cx, grid_cy = np.meshgrid(cx, cy, indexing="ij")
                octave_field = map_coordinates(
                    coarse,
                    [grid_cx, grid_cy],
                    order=3,
                    mode="nearest",
                )
                z_rough += amp * octave_field
                amp *= 0.5

            std = float(np.std(z_rough))
            if std > 1e-9:
                z_rough = (z_rough - float(np.mean(z_rough))) * (cfg.roughness_m / std)
            else:
                z_rough.fill(0.0)

        elevations = z_ridge + z_walls + z_rough
        super().__init__(elevations_m=elevations, bounds_xy_m=(xmin, xmax, ymin, ymax))


class GeoTiffTerrain(GridTerrain):
    """Projected GeoTIFF DEM terrain loader (lazy-imports optional `rasterio`).

    Documented Limitation (SPEC §3.1, §8.4):
        Standard 30 m Copernicus / SRTM GeoTIFF tiles are Digital Surface Models (DSM)
        that include tree canopy and structures and are coarse relative to 20-80 m AGL
        low-altitude UAV flight. Supply high-resolution (5-10 m) local DEM grids in the
        approach corridor when studying NOE terrain-masking sensitivity.
    """

    def __init__(self, path: str | Path, cfg: TerrainConfig | None = None) -> None:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                "GeoTiffTerrain requires the optional 'rasterio' package "
                "(install inside .venv via: uv pip install --python .venv/bin/python "
                "'cuas-sim[geo]'). Note: standard 30 m DSM tiles are coarse relative to "
                "20-80 m AGL flight; use 5-10 m local grids where available."
            ) from exc

        tif_path = Path(path)
        if not tif_path.exists():
            raise FileNotFoundError(f"GeoTIFF DEM file not found: {tif_path}")

        with rasterio.open(tif_path) as src:
            band = src.read(1).astype(np.float64)
            nodata = src.nodata
            if nodata is not None:
                valid = band != nodata
                fill = float(np.nanmedian(band[valid])) if np.any(valid) else 0.0
                band = np.where(valid, band, fill)
            if not np.all(np.isfinite(band)):
                finite_mask = np.isfinite(band)
                fill = float(np.median(band[finite_mask])) if np.any(finite_mask) else 0.0
                band = np.where(finite_mask, band, fill)

            # Raster rows run top-to-bottom (North->South); ENU +Y runs South->North.
            # Convert raster (row, col) -> grid (ix, iy) with x East and y North.
            band_sn = np.flipud(band)
            elevations = np.ascontiguousarray(band_sn.T, dtype=np.float64)

            if cfg is not None:
                bounds_xy = (
                    float(cfg.bounds_xy_m[0]),
                    float(cfg.bounds_xy_m[1]),
                    float(cfg.bounds_xy_m[2]),
                    float(cfg.bounds_xy_m[3]),
                )
            else:
                b = src.bounds
                cx = 0.5 * (b.left + b.right)
                cy = 0.5 * (b.bottom + b.top)
                bounds_xy = (
                    float(b.left - cx),
                    float(b.right - cx),
                    float(b.bottom - cy),
                    float(b.top - cy),
                )

        self.geotiff_path = tif_path
        super().__init__(elevations_m=elevations, bounds_xy_m=bounds_xy)


def build_terrain(cfg: TerrainConfig) -> TerrainProvider:
    """Construct the configured TerrainProvider from a validated TerrainConfig."""
    if cfg.kind == "parametric":
        return ParametricMountainTerrain(cfg)
    if cfg.kind == "geotiff":
        if not cfg.geotiff_path:
            raise ValueError("TerrainConfig.geotiff_path must be set when kind='geotiff'")
        return GeoTiffTerrain(cfg.geotiff_path, cfg=cfg)
    raise ValueError(f"Unsupported terrain kind: {cfg.kind!r}")
