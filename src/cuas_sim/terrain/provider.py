"""Unified TerrainProvider: parametric mountain generator and GeoTIFF DEM loader (SPEC §3.1).

Both providers are regular grids sampled with O(1) vectorized bilinear interpolation.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


_SCALARS = (float, int, np.float64, np.float32, np.int64)


class GridTerrain:
    """Regular-grid DEM. ``z[ix, iy]`` at x = x0 + ix*res, y = y0 + iy*res (meters ASL)."""

    def __init__(self, z: np.ndarray, res_m: float, x0: float = 0.0, y0: float = 0.0):
        self.z = np.ascontiguousarray(z, dtype=np.float64)
        self.res = float(res_m)
        self.x0, self.y0 = float(x0), float(y0)
        self.nx, self.ny = self.z.shape
        gx, gy = np.gradient(self.z, self.res)
        self._gx, self._gy = gx, gy

    # -- interface ---------------------------------------------------------------------------
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x0 + (self.nx - 1) * self.res, self.y0 + (self.ny - 1) * self.res)

    def _bilinear(self, grid: np.ndarray, x, y):
        if type(x) in _SCALARS and type(y) in _SCALARS:
            # scalar fast path (same IEEE-754 double operations as the array path, without ufunc overhead)
            fx = min(max((float(x) - self.x0) / self.res, 0.0), self.nx - 1.000001)
            fy = min(max((float(y) - self.y0) / self.res, 0.0), self.ny - 1.000001)
            ix, iy = int(fx), int(fy)
            tx, ty = fx - ix, fy - iy
            z00 = grid[ix, iy]
            z10 = grid[ix + 1, iy]
            z01 = grid[ix, iy + 1]
            z11 = grid[ix + 1, iy + 1]
            return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty
        fx = np.clip((np.asarray(x, dtype=float) - self.x0) / self.res, 0.0, self.nx - 1.000001)
        fy = np.clip((np.asarray(y, dtype=float) - self.y0) / self.res, 0.0, self.ny - 1.000001)
        ix = fx.astype(np.intp)
        iy = fy.astype(np.intp)
        tx = fx - ix
        ty = fy - iy
        z00 = grid[ix, iy]
        z10 = grid[ix + 1, iy]
        z01 = grid[ix, iy + 1]
        z11 = grid[ix + 1, iy + 1]
        return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty

    def elevation(self, x, y):
        """Elevation ASL; scalar in -> float out, arrays in -> array out."""
        out = self._bilinear(self.z, x, y)
        return float(out) if np.ndim(out) == 0 else out

    def surface_normal(self, x, y) -> np.ndarray:
        gx = self._bilinear(self._gx, x, y)
        gy = self._bilinear(self._gy, x, y)
        n = np.stack([-np.asarray(gx), -np.asarray(gy), np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def grid_coords(self) -> tuple[np.ndarray, np.ndarray]:
        return self.x0 + np.arange(self.nx) * self.res, self.y0 + np.arange(self.ny) * self.res

    def content_hash(self) -> str:
        h = hashlib.sha256(self.z.astype(np.float32).tobytes())
        h.update(np.array([self.res, self.x0, self.y0]).tobytes())
        return h.hexdigest()[:16]


@dataclass(frozen=True)
class MountainParams:
    size_x_m: float = 8000.0
    size_y_m: float = 6000.0
    res_m: float = 40.0
    base_elev_m: float = 600.0
    ridge_x_m: float = 3600.0
    ridge_height_m: float = 450.0
    ridge_width_m: float = 650.0
    valley_width_m: float = 500.0
    valley_y_m: float | None = None  # default: domain centre
    flank_slope: float = 0.06  # m rise per m away from valley axis
    roughness_m: float = 25.0  # std-dev of multi-octave fractal relief
    terrain_seed: int = 7


def _fbm(nx: int, ny: int, rng: np.random.Generator, octaves: int = 5, base_cells: int = 4) -> np.ndarray:
    """Multi-octave value-noise fBm (bicubic-upsampled lattices), normalized to unit std."""
    out = np.zeros((nx, ny))
    amp = 1.0
    cells = base_cells
    for _ in range(octaves):
        lat = rng.standard_normal((cells + 3, cells + 3))
        zx = (nx + 2 * nx / cells) / lat.shape[0]
        zy = (ny + 2 * ny / cells) / lat.shape[1]
        up = ndimage.zoom(lat, (zx, zy), order=3)
        ox = (up.shape[0] - nx) // 2
        oy = (up.shape[1] - ny) // 2
        out += amp * up[ox : ox + nx, oy : oy + ny]
        amp *= 0.5
        cells *= 2
    out -= out.mean()
    s = out.std()
    return out / s if s > 0 else out


class ParametricMountainTerrain(GridTerrain):
    """Ridge crossing the approach axis, notched by an E-W valley, valley flanks and fractal roughness."""

    def __init__(self, params: MountainParams | None = None, **overrides):
        p = params or MountainParams()
        if overrides:
            p = MountainParams(**{**asdict(p), **overrides})
        self.params = p
        nx = int(round(p.size_x_m / p.res_m)) + 1
        ny = int(round(p.size_y_m / p.res_m)) + 1
        x = np.arange(nx) * p.res_m
        y = np.arange(ny) * p.res_m
        X, Y = np.meshgrid(x, y, indexing="ij")
        yc = p.size_y_m / 2 if p.valley_y_m is None else p.valley_y_m
        dy = Y - yc
        valley_notch = 1.0 - np.exp(-((dy / p.valley_width_m) ** 2))
        ridge = p.ridge_height_m * np.exp(-(((X - p.ridge_x_m) / p.ridge_width_m) ** 2)) * valley_notch
        flanks = p.flank_slope * np.abs(dy)
        rng = np.random.Generator(np.random.PCG64(p.terrain_seed))
        rough = p.roughness_m * _fbm(nx, ny, rng) if p.roughness_m > 0 else 0.0
        z = p.base_elev_m + ridge + flanks + rough
        super().__init__(z, p.res_m)


class GeoTiffTerrain(GridTerrain):
    """Projected GeoTIFF DEM via rasterio (optional extra ``geo``).

    Documented limitation: 30 m Copernicus/SRTM tiles are Digital Surface Models (canopy and
    structures included) and are coarse relative to 20-80 m AGL flight; prefer 5-10 m local grids
    in the approach corridor.
    """

    def __init__(self, path: str, band: int = 1):
        try:
            import rasterio  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("GeoTiffTerrain requires `uv pip install --python .venv -e .[geo]`") from e
        with rasterio.open(path) as ds:
            arr = ds.read(band).astype(np.float64)
            tr = ds.transform
            if abs(abs(tr.a) - abs(tr.e)) > 1e-6:
                raise ValueError("GeoTiffTerrain requires square pixels in a projected CRS")
            res = abs(tr.a)
            # raster rows go north->south; convert to z[ix, iy] with iy increasing north
            z = np.flipud(arr).T
            x0 = tr.c + res / 2
            y0 = tr.f - (arr.shape[0] - 0.5) * res
        super().__init__(z, res, x0, y0)
