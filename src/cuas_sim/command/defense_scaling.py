"""Size the Blue defence to the raid (``ScenarioConfig.defense_scaling``).

``mode: fixed`` (the default, and what every scenario without the block gets) leaves the order untouched, so
pre-existing scenarios and the sealed gauntlet stay bit-identical.  ``mode: ratio`` derives the inventory from the
Red raid in the scenario (what an air-defence planner sizes against: the *expected* raid, not live truth):

* threat weights: each Red air platform counts 1; decoys count ``decoy_weight`` when ``count_decoys`` (radar
  reflector decoys are hard to tell from armed OWA on radar, so planners size against them); FPV quads count
  ``fpv_weight_interceptors`` toward interceptors (they are a gun / EW problem) and ``fpv_weight_guns`` toward guns.
* interceptors = ceil(T_ix * interceptors_per_threat), on launchers of ``rails_per_launcher`` ready rounds plus
  ``reloads_per_launcher`` full reloads each (``launcher_reload_s`` per reload).
* guns = ceil(T_gun * gun_rounds_per_threat / gun_ready_rounds), each with ``gun_ready_rounds`` and
  ``gun_reload_s``.
* jammers = ceil(T_all / threats_per_jammer) (0 = keep the scenario's jammers).
* every count is clamped to its [min, max] cap.

Existing emplacements in the order are reused first (they keep their names, DAL weights and siting); any that the
ratio does not need stay on the map unarmed (0 rounds), so the defended-asset list is unchanged.  Extra
emplacements are sited deterministically on a golden-angle lattice around the installation and nudged off
structure footprints (``terrain.siting._clear``, the same clearance test as the masking-aware siting) and away
from other Blue sites.  Static planning only: no WorldState, no RNG.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator

FPV_PLATFORMS = ("AIR_QUADCOPTER",)
GROUND_PLATFORMS = ("GROUND_WHEELED", "GROUND_TRACKED")


class DefenseScaling(BaseModel):
    """Raid-relative Blue inventory.  Defaults and sources: docs/CALIBRATION.md "Defence sizing ratios"."""

    model_config = {"extra": "forbid"}

    mode: Literal["fixed", "ratio"] = "fixed"
    # --- what counts as a threat ---
    count_decoys: bool = True
    decoy_weight: float = Field(1.0, ge=0.0)
    fpv_weight_interceptors: float = Field(0.0, ge=0.0)
    fpv_weight_guns: float = Field(1.0, ge=0.0)
    # --- interceptors (Coyote-class, FS-LIDS 4-pack launchers) ---
    interceptors_per_threat: float = Field(2.0, ge=0.0)
    rails_per_launcher: int = Field(4, ge=1)
    reloads_per_launcher: int = Field(5, ge=0)
    launcher_reload_s: float = Field(120.0, ge=0.0)
    min_interceptors: int = Field(0, ge=0)
    max_interceptors: int = Field(480, ge=0)
    min_launchers: int = Field(0, ge=0)
    max_launchers: int = Field(20, ge=0)
    # --- guns (35 mm revolver, Skynex class) ---
    gun_rounds_per_threat: float = Field(30.0, ge=0.0)
    gun_ready_rounds: int = Field(252, ge=1)
    gun_reload_s: float = Field(300.0, ge=0.0)
    min_guns: int = Field(0, ge=0)
    max_guns: int = Field(16, ge=0)
    # --- RF jammers ---
    threats_per_jammer: float = Field(40.0, ge=0.0)
    min_jammers: int = Field(1, ge=0)
    max_jammers: int = Field(4, ge=0)
    # --- siting of added emplacements ---
    site_center_xy: list[float] | None = None  # None = installation centre (or mean of existing Blue sites)
    site_radius_xy: list[float] = Field(default_factory=lambda: [700.0, 360.0])  # ellipse semi-axes (m)
    site_clearance_m: float = Field(15.0, ge=0.0)
    site_spacing_m: float = Field(40.0, ge=0.0)

    @model_validator(mode="after")
    def _caps(self):
        for a, b in (
            ("min_interceptors", "max_interceptors"),
            ("min_launchers", "max_launchers"),
            ("min_guns", "max_guns"),
            ("min_jammers", "max_jammers"),
        ):
            if getattr(self, a) > getattr(self, b):
                raise ValueError(f"defense_scaling.{a} ({getattr(self, a)}) > {b} ({getattr(self, b)})")
        if len(self.site_radius_xy) != 2 or (
            self.site_center_xy is not None and len(self.site_center_xy) != 2
        ):
            raise ValueError("defense_scaling.site_center_xy / site_radius_xy must be [x, y]")
        return self


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _ceil(x: float) -> int:
    return int(math.ceil(x - 1e-9)) if x > 0 else 0


def classify(rp) -> str:
    """'strike' | 'decoy' | 'fpv' | 'ground' | 'isr' for a RedPlatformSpec (airframe profile first)."""
    from cuas_sim.platforms.profiles import get_profile

    prof = get_profile(getattr(rp, "airframe", None))
    given = rp.model_fields_set
    platform = rp.platform if (prof is None or "platform" in given) else prof.platform
    role = rp.role if (prof is None or "role" in given) else prof.role
    if platform in GROUND_PLATFORMS:
        return "ground"
    if role == "decoy":
        return "decoy"
    if role == "isr":
        return "isr"
    if platform in FPV_PLATFORMS:
        return "fpv"
    return "strike"


def threat_counts(cfg, ds: DefenseScaling) -> dict:
    n = {"strike": 0, "decoy": 0, "fpv": 0, "ground": 0, "isr": 0}
    for rp in cfg.red.platforms:
        n[classify(rp)] += 1
    dec = ds.decoy_weight if ds.count_decoys else 0.0
    t_ix = n["strike"] + dec * n["decoy"] + ds.fpv_weight_interceptors * n["fpv"]
    t_gun = n["strike"] + dec * n["decoy"] + ds.fpv_weight_guns * n["fpv"]
    t_all = n["strike"] + dec * n["decoy"] + n["fpv"]
    return {**n, "t_interceptor": t_ix, "t_gun": t_gun, "t_all": t_all}


def plan_inventory(cfg, ds: DefenseScaling) -> dict:
    """Counts only (no siting): interceptors, launchers, per-launcher loads, guns, jammers."""
    tc = threat_counts(cfg, ds)
    per_l = ds.rails_per_launcher * (1 + ds.reloads_per_launcher)
    n_ix = _clamp(
        _ceil(tc["t_interceptor"] * ds.interceptors_per_threat), ds.min_interceptors, ds.max_interceptors
    )
    n_l = _clamp(_ceil(n_ix / per_l), ds.min_launchers, ds.max_launchers)
    n_ix = min(n_ix, n_l * per_l)
    loads = [n_ix // n_l + (1 if k < n_ix % n_l else 0) for k in range(n_l)] if n_l else []
    n_g = _clamp(
        _ceil(tc["t_gun"] * ds.gun_rounds_per_threat / ds.gun_ready_rounds), ds.min_guns, ds.max_guns
    )
    if ds.threats_per_jammer > 0:
        n_j = _clamp(_ceil(tc["t_all"] / ds.threats_per_jammer), ds.min_jammers, ds.max_jammers)
    else:
        n_j = sum(1 for s in cfg.blue.sites if s.role == "jammer")
    return {
        "threats": tc,
        "interceptors": n_ix,
        "launchers": n_l,
        "launcher_loads": loads,
        "guns": n_g,
        "gun_ready_rounds_total": n_g * ds.gun_ready_rounds,
        "jammers": n_j,
    }


_GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
_OFFSETS = [(0.0, 0.0)] + [
    (r * math.cos(a), r * math.sin(a))
    for r in (20.0, 40.0, 60.0, 80.0, 100.0, 130.0)
    for a in [k * math.pi / 4 for k in range(8)]
]


def _center(cfg, layout, ds: DefenseScaling) -> tuple[float, float]:
    if ds.site_center_xy is not None:
        return float(ds.site_center_xy[0]), float(ds.site_center_xy[1])
    if layout is not None and getattr(layout, "n", 0):
        return float((layout.cx.min() + layout.cx.max()) / 2.0), float(
            (layout.cy.min() + layout.cy.max()) / 2.0
        )
    xs = [s.x for s in cfg.blue.sites] or [0.0]
    ys = [s.y for s in cfg.blue.sites] or [0.0]
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


def _site_points(
    cfg, layout, ds: DefenseScaling, n: int, phase: float, taken: list
) -> list[tuple[float, float]]:
    from cuas_sim.terrain.siting import _clear

    cx, cy = _center(cfg, layout, ds)
    ax, ay = ds.site_radius_xy
    out = []
    k = 0
    while len(out) < n and k < 50 * (n + 1):
        a = phase + k * _GOLDEN
        f = 1.0 if k % 3 != 2 else 0.6  # two outer-ring points per inner-ring point
        bx, by = cx + f * ax * math.cos(a), cy + f * ay * math.sin(a)
        k += 1
        for dx, dy in _OFFSETS:
            x, y = round(bx + dx, 1), round(by + dy, 1)
            if not _clear(layout, x, y, ds.site_clearance_m):
                continue
            if any((x - tx) ** 2 + (y - ty) ** 2 < ds.site_spacing_m**2 for tx, ty in taken):
                continue
            out.append((x, y))
            taken.append((x, y))
            break
    if len(out) < n:
        raise ValueError(f"defense_scaling: could only site {len(out)} of {n} emplacements")
    return out


def resolve_defense(cfg, layout=None):
    """Return ``cfg`` unchanged (mode fixed / no block) or a copy whose Blue order is sized to the raid."""
    ds = getattr(cfg, "defense_scaling", None)
    if ds is None or ds.mode == "fixed":
        return cfg
    from cuas_sim.command.schemas import SiteSpec

    inv = plan_inventory(cfg, ds)
    sites = [s.model_copy() for s in cfg.blue.sites]
    taken = [(s.x, s.y) for s in sites]

    def _arm(role: str, n: int, phase: float, proto: dict, arm, prefix: str) -> None:
        existing = [s for s in sites if s.role == role]
        for k, s in enumerate(existing):
            arm(s, k)
        extra = max(0, n - len(existing))
        for j, (x, y) in enumerate(_site_points(cfg, layout, ds, extra, phase, taken)):
            s = SiteSpec(name=f"{prefix}_r{j + 1:02d}", x=x, y=y, role=role, **proto)
            arm(s, len(existing) + j)
            sites.append(s)

    loads = inv["launcher_loads"]

    def arm_launcher(s, k):
        load = loads[k] if k < len(loads) else 0
        s.rails = min(ds.rails_per_launcher, load)
        s.reserve_rounds = max(0, load - ds.rails_per_launcher)
        s.reload_s = ds.launcher_reload_s

    def arm_gun(s, k):
        s.ammo = ds.gun_ready_rounds if k < inv["guns"] else 0
        s.reload_s = ds.gun_reload_s if k < inv["guns"] else 0.0

    def arm_jammer(s, k):
        s.active = k < inv["jammers"]

    _arm("launcher", inv["launchers"], 0.3, {"unit_cost": 180_000.0}, arm_launcher, "launcher")
    _arm("shorad", inv["guns"], 1.9, {"mast_height_m": 6.0, "unit_cost": 320_000.0}, arm_gun, "shorad")
    _arm("jammer", inv["jammers"], 3.4, {"mast_height_m": 12.0, "unit_cost": 120_000.0}, arm_jammer, "jammer")
    blue = cfg.blue.model_copy(update={"sites": sites})
    return cfg.model_copy(update={"blue": blue, "resolved_inventory": inv})


def apply_overrides(data: dict, sets: list[str] | None) -> dict:
    """Apply ``key.path=value`` overrides (YAML-parsed values) to a raw scenario dict, e.g.
    ``defense_scaling.interceptors_per_threat=1.5`` or ``defense_scaling.mode=fixed``."""
    import yaml

    for item in sets or []:
        if "=" not in item:
            raise ValueError(f"--set expects key.path=value, got {item!r}")
        key, val = item.split("=", 1)
        parts = key.strip().split(".")
        d = data
        for p in parts[:-1]:
            if d.get(p) is None:
                d[p] = {}
            d = d[p]
        d[parts[-1]] = yaml.safe_load(val)
    return data
