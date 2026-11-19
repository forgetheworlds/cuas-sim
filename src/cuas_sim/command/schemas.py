"""Pydantic schemas: BlueDefenseOrder, RedStrikePlan, NegationOrder, Costs (SPEC §6.1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from cuas_sim.command.defense_scaling import DefenseScaling
from cuas_sim.core.enums import WCS


class SiteSpec(BaseModel):
    name: str
    x: float
    y: float
    z: float | None = None  # None -> sit on terrain
    mast_height_m: float = 8.0
    role: Literal["radar", "launcher", "defended_asset", "shorad", "jammer", "esm", "eo_ir"] = "radar"
    bounding_radius_m: float = 2.0
    unit_cost: float = 100_000.0
    vulnerability: Literal["soft", "hardened"] = "soft"
    # Per-site inventory (set by command.defense_scaling in ratio mode; None = the order / calibration default).
    ammo: int | None = None  # shorad: ready rounds
    reload_s: float | None = None  # shorad magazine / launcher reload time
    rails: int | None = None  # launcher: ready rounds on the rails
    reserve_rounds: int | None = None  # launcher: reload rounds held at the site
    active: bool = True  # jammer: radiating (False = emplacement left unmanned)


class BlueDefenseOrder(BaseModel):
    sites: list[SiteSpec] = Field(default_factory=list)
    wcs: WCS = WCS.WEAPONS_FREE
    dal_weights: dict[str, float] = Field(default_factory=dict)
    max_salvo: int = 2
    interceptor_rails: int = 2
    min_engage_range_m: float = 200.0
    max_engage_range_m: float = 6000.0
    allow_false_tracks: bool = False
    N_prime: float = 4.0
    seeker_range_m: float = 800.0


class RedPlatformSpec(BaseModel):
    name: str
    platform: Literal["AIR_FIXED_WING", "AIR_QUADCOPTER", "GROUND_WHEELED", "GROUND_TRACKED"] = (
        "AIR_FIXED_WING"
    )
    x: float
    y: float
    z: float
    heading_rad: float = 0.0
    speed_mps: float = 35.0
    role: Literal["strike", "isr", "decoy"] = "strike"
    base_rcs_m2: float = 0.05
    warhead_mass_kg: float = 5.0
    bounding_radius_m: float = 0.8
    unit_cost: float = 15_000.0
    waypoints: list[list[float]] = Field(default_factory=list)  # [[x,y,z_or_agl], ...]
    alt_mode: Literal["ASL", "AGL"] = "ASL"
    desired_alt_m: float = 900.0
    policy: str = "baseline_strike"
    policy_params: dict = Field(default_factory=dict)
    emit_rf: bool = False
    micro_doppler_rcs: float = 0.0
    # M5-scale: open-source-calibrated airframe class (platforms/profiles.py).  When set, platform / role / speed /
    # RCS / warhead / size / cost default to the profile unless given explicitly; None = legacy M0-M5 model.
    airframe: str | None = None
    launch_t: float = 0.0  # staggered launch: the platform enters the fight at this time (0 = at start)
    gcs_xy: list[float] | None = None  # RF-link FPV ground control station (default: launch point)


class RedStrikePlan(BaseModel):
    platforms: list[RedPlatformSpec] = Field(default_factory=list)
    budget: float = 100_000.0
    emcon: Literal["silent", "intermittent", "radiate"] = "silent"


class NegationOrder(BaseModel):
    """CommandByNegation (SPEC §2.2 stage 4, §6.1): a human C2 override that takes effect only after
    ``issue_t + cognitive_delay_s``.  Supported payloads: ENGAGE_HOLD {duration_s} (WEAPONS_HOLD on every
    layer
    for the window), SET_WCS {wcs, layer: all|interceptor|shorad, duration_s?}, SET_SALVO {max_salvo},
    SHIFT_EW_SECTOR {bearing_rad}, TOGGLE_RADAR_EMCON {duration_s} (radar dark), RELEASE_RESERVE_WAVE /
    ABORT_MISSION (Red-side kinds: logged, no Blue effect)."""

    kind: Literal[
        "ENGAGE_HOLD",
        "SHIFT_EW_SECTOR",
        "SET_WCS",
        "SET_SALVO",
        "TOGGLE_RADAR_EMCON",
        "RELEASE_RESERVE_WAVE",
        "ABORT_MISSION",
    ]
    payload: dict = Field(default_factory=dict)
    issue_t: float = 0.0
    cognitive_delay_s: float = 8.0


class ScenarioConfig(BaseModel):
    name: str = "baseline_m0"
    duration_s: float = 85.0
    dt: float = 0.02
    master_seed: int = 1
    terrain: dict = Field(default_factory=dict)
    blue: BlueDefenseOrder = Field(default_factory=BlueDefenseOrder)
    red: RedStrikePlan = Field(default_factory=RedStrikePlan)
    wind_mean_mps: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    wind_gust_sigma: float = 0.0
    record_telemetry: bool = False
    radar: dict = Field(default_factory=dict)
    epistemic: dict = Field(default_factory=dict)
    # Stop 2 s after the last Red air platform is gone (sweeps); bench disables it.
    early_stop: bool = True
    # M4: Blue CommandByNegation orders (empty = no human overrides; identical to M0-M3 behaviour)
    negation_orders: list[NegationOrder] = Field(default_factory=list)
    # M5: installation layout (path under scenarios/bases or inline dict); None = M0-M4 behaviour, bit-
    # identical
    installation: str | dict | None = None
    # M5-scale: Blue/EW calibration set (platforms/profiles.py: "osint_2026"); None = legacy parameters.
    calibration: str | None = None
    # WorldState slot capacity; None = 64, or the next multiple of 64 that fits sites + interceptors + Red.
    capacity: int | None = None
    # Kernel: "auto" = vectorised scale kernel when calibrated / airframe profiles / capacity > 64, else the legacy
    # per-slot loops (bit-identical M0-M5); "legacy" / "vector" force one.
    kernel: Literal["auto", "legacy", "vector"] = "auto"
    # Raid-relative Blue inventory (command/defense_scaling.py); None or mode "fixed" = the order as written.
    defense_scaling: DefenseScaling | None = None
    # Filled by resolve_defense (ratio mode): threat counts and the derived inventory, for reports.
    resolved_inventory: dict | None = None
