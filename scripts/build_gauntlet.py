"""One-off generator for the read-only 3-Tier Defense Gauntlet suites (SPEC §6.3).

Writes scenarios/gauntlet/tier{1,2,3}_{dev,heldout}.yaml + MANIFEST.sha256 and marks them read-only.
The generated YAMLs are the source of truth (checked in); re-running is a deliberate, reviewed act.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scenarios/gauntlet"
DAL_W = {"radar": 0.35, "launcher": 0.25, "dal_bunker": 0.40}
COST = {"radar": 250000, "launcher": 180000, "shorad": 320000, "jammer": 120000, "esm": 90000, "eo_ir": 70000}
BASE = {
    "radar": (4200, 2500),
    "launcher": (4500, 2300),
    "shorad": (3800, 2500),
    "jammer": (4000, 2700),
    "esm": (4400, 2600),
    "eo_ir": (4800, 2500),
}
TIER_ROLES = {
    1: ("radar", "launcher"),
    2: ("radar", "launcher", "shorad", "jammer"),
    3: ("radar", "launcher", "shorad", "jammer", "esm", "eo_ir"),
}
INTEL = {1: 150.0, 2: 300.0, 3: 300.0}
EPI_BOUNDS = {
    "clutter_agl_m": (40.0, 120.0),
    "notch_mps": (1.5, 5.0),
    "c2_latency_mu": (0.0, 1.2),
    "terrain_roughness_m": (5.0, 40.0),
    "wind_mps": (0.0, 8.0),
}


def terrain(seed: int, rough: float) -> dict:
    return dict(
        size_x_m=8000,
        size_y_m=5000,
        res_m=80,
        base_elev_m=600,
        ridge_x_m=4000,
        ridge_height_m=400,
        ridge_width_m=700,
        valley_width_m=450,
        flank_slope=0.05,
        roughness_m=rough,
        terrain_seed=seed,
    )


def order(name: str, tier: int, rng: np.random.Generator, jitter: float, epistemic: bool) -> dict:
    sites = []
    for role in TIER_ROLES[tier]:
        bx, by = BASE[role]
        s = {
            "name": "radar_ridge" if role == "radar" else ("launcher_1" if role == "launcher" else role),
            "x": round(float(bx + rng.normal(0, jitter)), 1),
            "y": round(float(by + rng.normal(0, jitter)), 1),
            "role": role,
            "unit_cost": COST[role],
            "vulnerability": "soft",
        }
        if role in ("radar", "shorad", "eo_ir"):
            s["mast_height_m"] = {"radar": 12, "shorad": 3, "eo_ir": 6}[role]
        sites.append(s)
    sites.append(
        {
            "name": "dal_bunker",
            "x": 5200,
            "y": 2500,
            "role": "defended_asset",
            "bounding_radius_m": 4,
            "unit_cost": 500000,
            "vulnerability": "hardened",
        }
    )
    o = {
        "name": name,
        "wcs": int(rng.choice([1, 2], p=[0.35, 0.65])),
        "max_salvo": int(rng.choice([1, 2])),
        "interceptor_rails": int(rng.choice([1, 2], p=[0.3, 0.7])),
        "min_engage_range_m": 300,
        "max_engage_range_m": 7000,
        "N_prime": 4.0,
        "seeker_range_m": 900,
        "dal_weights": {
            "radar_ridge": DAL_W["radar"],
            "launcher_1": DAL_W["launcher"],
            "dal_bunker": DAL_W["dal_bunker"],
        },
        "sites": sites,
    }
    if epistemic:
        o["epistemic"] = {k: round(float(rng.uniform(lo, hi)), 3) for k, (lo, hi) in EPI_BOUNDS.items()}
    return o


def suite(tier: int, kind: str) -> dict:
    held = kind == "heldout"
    rng = np.random.Generator(np.random.PCG64(1000 * tier + (77 if held else 0)))
    n = 4 if held else 3
    jitter = 160.0 if held else 90.0
    orders = [
        order(f"t{tier}_{'ho' if held else 'dev'}_{chr(97 + i)}", tier, rng, jitter, tier == 3)
        for i in range(n)
    ]
    return {
        "tier": tier,
        "suite": kind,
        "read_only": True,
        "description": {
            1: "Mountain Screen: PD radar + 2-rail interceptors",
            2: "Layered Fortress: + valley SHORAD 35 mm airburst + comms/GNSS jammer",
            3: "Full Red-Team Boss: + passive ESM + EO/IR + order distribution + epistemic sweeps",
        }[tier],
        "intel_sigma_m": INTEL[tier] + (50.0 if held and tier == 3 else 0.0),
        "duration_s": 120,
        "red_constraints": {
            "budget": 50000,
            "launch_box": {"x": [1200, 2000], "y": [1500, 3500]},
            "max_platforms": 8,
        },
        "terrain": terrain(7 if not held else 19 + tier * 4, 20.0 if not held else 30.0 + 2 * tier),
        "blue_orders": orders,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for tier in (1, 2, 3):
        for kind in ("dev", "heldout"):
            p = OUT / f"tier{tier}_{kind}.yaml"
            if p.exists():
                os.chmod(p, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
            p.write_text(yaml.safe_dump(suite(tier, kind), sort_keys=False))
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    m = OUT / "MANIFEST.sha256"
    if m.exists():
        os.chmod(m, stat.S_IRUSR | stat.S_IWUSR)
    m.write_text("\n".join(lines) + "\n")
    os.chmod(m, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
