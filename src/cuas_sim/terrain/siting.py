"""Masking-aware Blue sensor siting (M5): low-altitude coverage including structure / wall occlusion.

Coverage of a site = fraction of grid cells in an annulus [r_min, r_max] (all azimuths: the threat axis is not
assumed) at which a target ``agl`` metres above the (graded) terrain is above the site's minimum visible
altitude
(terrain viewshed + installation occluders, exactly the ``ViewshedGrid`` the engine uses).  ``best_site``
searches a
local candidate lattice around the nominal position (excluding structure footprints + clearance) and optional
mast
extensions, maximising mean coverage over the requested AGL bands.  Static map analysis only: never imports
WorldState, the engine or systems.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.terrain.viewshed import ViewshedGrid


def coverage(
    terrain,
    layout,
    xy,
    mast_m: float,
    agl=(30.0, 60.0),
    r_min: float = 300.0,
    r_max: float = 5000.0,
    occlusion: bool = True,
) -> dict[float, float]:
    vs = ViewshedGrid(terrain, xy, mast_m, occluders=layout if occlusion else None)
    xs, ys = terrain.grid_coords()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X - xy[0], Y - xy[1])
    ring = (r >= r_min) & (r <= r_max)
    zt = terrain.z
    return {float(a): float(np.mean((zt + a)[ring] >= vs.grid[ring])) for a in agl}


def _clear(layout, x: float, y: float, clearance: float) -> bool:
    if layout is None or layout.n == 0:
        return True
    return not bool(np.any(layout.contains_xy(x, y, margin=clearance)))


def best_site(
    terrain,
    layout,
    xy,
    mast_m: float,
    *,
    radius_m: float = 150.0,
    step_m: float = 25.0,
    mast_options=(0.0, 4.0),
    mast_penalty_per_m: float = 0.002,
    clearance_m: float = 6.0,
    agl=(30.0, 60.0),
    r_max: float = 5000.0,
    bounds=None,
) -> dict:
    """Search a (2 radius / step + 1)^2 lattice x mast extensions; returns the best site and its coverage.

    ``mast_penalty_per_m`` is subtracted per metre of extra mast (taller masts cost money and raise the
    sensor's own
    signature), so a taller mast is only chosen when it buys real coverage.  ``bounds`` = (x0, x1, y0, y1)."""
    base = coverage(terrain, layout, xy, mast_m, agl, r_max=r_max)
    best = {
        "x": float(xy[0]),
        "y": float(xy[1]),
        "mast_m": float(mast_m),
        "coverage": base,
        "score": float(np.mean(list(base.values()))),
    }
    offs = np.arange(-radius_m, radius_m + 1e-9, step_m)
    for dx in offs:
        for dy in offs:
            if dx * dx + dy * dy > radius_m * radius_m:
                continue
            x, y = float(xy[0] + dx), float(xy[1] + dy)
            if bounds is not None and not (bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3]):
                continue
            if not _clear(layout, x, y, clearance_m):
                continue
            for ext in mast_options:
                cov = coverage(terrain, layout, (x, y), mast_m + ext, agl, r_max=r_max)
                sc = float(np.mean(list(cov.values()))) - mast_penalty_per_m * ext
                if sc > best["score"] + 1e-9:
                    best = {"x": x, "y": y, "mast_m": float(mast_m + ext), "coverage": cov, "score": sc}
    best["nominal_coverage"] = base
    best["nominal_coverage_no_structures"] = coverage(
        terrain, layout, xy, mast_m, agl, r_max=r_max, occlusion=False
    )
    return best
