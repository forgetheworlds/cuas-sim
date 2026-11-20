"""Pydantic v2 scenario, order, cost, and validity envelope schemas (SPEC §6, §7, §8.4).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_VALIDITY_ENVELOPE: tuple[str, ...] = (
    "1. 3-DOF point-mass + actuator lag (no 6-DOF aerodynamics, stall/spin, or inner PID loops).",
    (
        "2. Analytical 1/R^3 ground clutter + bounded grazing factor "
        "(no pulse-level IQ or coherent two-ray rough-surface multipath)."
    ),
    "3. Analytical EO/IR & passive RF ESM (no computer vision or pixel rendering in the loop).",
    "4. Discrete-time 50 Hz (dt=0.02 s) swept-segment CPA endgame.",
    (
        "5. DEM resolution vs. flight AGL caveat "
        "(coarse DSM tiles simplify micro-terrain relative to 20-80 m AGL flight)."
    ),
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TerrainConfig(_StrictModel):
    kind: Literal["parametric", "geotiff"] = "parametric"
    bounds_xy_m: tuple[float, float, float, float] = (-4000.0, 4000.0, -4000.0, 4000.0)
    grid_res_m: float = Field(default=20.0, gt=0.0)
    ridge_x_m: float = 0.0
    ridge_height_m: float = Field(default=450.0, ge=0.0)
    valley_width_m: float = Field(default=900.0, gt=0.0)
    flank_slope: float = Field(default=0.35, ge=0.0)
    roughness_m: float = Field(default=25.0, ge=0.0)
    terrain_seed: int = 42
    geotiff_path: str | None = None


class WindConfig(_StrictModel):
    enabled: bool = False
    mean_xy_mps: tuple[float, float] = (0.0, 0.0)
    gust_sigma_mps: float = Field(default=0.0, ge=0.0)
    gust_tau_s: float = Field(default=5.0, gt=0.0)


class RadarConfig(_StrictModel):
    enabled: bool = True
    scan_hz: float = Field(default=2.0, gt=0.0)
    k_radar: float = Field(default=1e14, gt=0.0)  # notional
    p_fa: float = Field(default=1e-6, gt=0.0, lt=1.0)
    clutter_agl_m: float = Field(default=150.0, ge=0.0)  # notional
    clutter_ref_cnr: float = Field(default=10.0, ge=0.0)  # notional
    clutter_ref_range_m: float = Field(default=2000.0, gt=0.0)  # notional
    notch_mps: float = Field(default=4.0, ge=0.0)  # notional
    notch_attenuation: float = Field(default=0.05, ge=0.0, le=1.0)  # notional
    lambda_fa: float = Field(default=1.5, ge=0.0)
    r_max_m: float = Field(default=8000.0, gt=0.0)
    sigma_r_m: float = Field(default=15.0, gt=0.0)  # notional
    sigma_az_rad: float = Field(default=0.015, gt=0.0)  # notional
    sigma_el_rad: float = Field(default=0.02, gt=0.0)  # notional
    sensor_mast_height_m: float = Field(default=6.0, ge=0.0)


class EsmConfig(_StrictModel):
    enabled: bool = False
    r_max_m: float = Field(default=10000.0, gt=0.0)
    sigma_az_rad: float = Field(default=0.035, gt=0.0)  # notional
    sensor_mast_height_m: float = Field(default=6.0, ge=0.0)


class EoirConfig(_StrictModel):
    enabled: bool = False
    r_max_m: float = Field(default=2500.0, gt=0.0)
    fov_deg: float = Field(default=30.0, gt=0.0, le=360.0)
    dwell_s: float = Field(default=0.5, ge=0.0)
    cep_at_1km_m: float = Field(default=5.0, ge=0.0)  # notional
    sensor_mast_height_m: float = Field(default=4.0, ge=0.0)


class JammerConfig(_StrictModel):
    enabled: bool = False
    r_max_m: float = Field(default=4000.0, gt=0.0)
    beamwidth_deg: float = Field(default=45.0, gt=0.0, le=360.0)
    azimuth_rad: float = 0.0
    comms_jam_power_w: float = Field(default=50.0, ge=0.0)  # notional
    gnss_jam_power_w: float = Field(default=50.0, ge=0.0)  # notional
    js_threshold_db: float = 3.0  # notional
    gnss_drift_rate_mps_sqrt: float = Field(default=1.5, ge=0.0)  # notional
    sensor_mast_height_m: float = Field(default=6.0, ge=0.0)


class ShoradConfig(_StrictModel):
    enabled: bool = False
    ammo: int = Field(default=24, ge=0)
    cooldown_s: float = Field(default=2.0, ge=0.0)
    r_min_m: float = Field(default=150.0, ge=0.0)
    r_max_m: float = Field(default=2200.0, gt=0.0)
    alt_min_m: float = Field(default=10.0, ge=0.0)
    alt_max_m: float = Field(default=1500.0, gt=0.0)
    muzzle_speed_mps: float = Field(default=1050.0, gt=0.0)  # notional
    slew_rate_rad_s: float = Field(default=1.5, gt=0.0)  # notional
    servo_jitter_rad: float = Field(default=0.002, ge=0.0)  # notional
    dispersion_rad: float = Field(default=0.003, ge=0.0)  # notional
    n_submunitions: int = Field(default=152, ge=1)  # notional
    cone_half_angle_rad: float = Field(default=0.04, gt=0.0)  # notional


class LauncherConfig(_StrictModel):
    enabled: bool = True
    rails: int = Field(default=2, ge=1)
    ammo: int = Field(default=4, ge=0)
    cooldown_s: float = Field(default=3.0, ge=0.0)
    r_min_m: float = Field(default=250.0, ge=0.0)
    r_max_m: float = Field(default=4500.0, gt=0.0)
    alt_min_m: float = Field(default=20.0, ge=0.0)
    alt_max_m: float = Field(default=2500.0, gt=0.0)


class InterceptorConfig(_StrictModel):
    boost_accel_mps2: float = Field(default=60.0, gt=0.0)  # notional
    boost_time_s: float = Field(default=1.8, ge=0.0)  # notional
    sustain_accel_mps2: float = Field(default=15.0, ge=0.0)  # notional
    sustain_time_s: float = Field(default=6.0, ge=0.0)  # notional
    drag_coeff: float = Field(default=0.0005, ge=0.0)  # notional
    max_g: float = Field(default=20.0, gt=0.0)  # notional
    tau_ap_s: float = Field(default=0.12, gt=0.0)  # notional
    pn_nav_gain: float = Field(default=4.0, ge=1.0)  # notional
    seeker_range_m: float = Field(default=600.0, ge=0.0)  # notional
    seeker_fov_deg: float = Field(default=45.0, gt=0.0, le=180.0)  # notional
    warhead_mode: Literal["HIT_TO_KILL", "PROX_FRAG"] = "PROX_FRAG"
    fuze_radius_m: float = Field(default=2.5, ge=0.0)  # notional
    bounding_radius_m: float = Field(default=0.15, gt=0.0)  # notional
    unit_cost: float = Field(default=25000.0, ge=0.0)  # notional


class SiteConfig(_StrictModel):
    name: str
    pos_xy_m: tuple[float, float]
    role: Literal[
        "RADAR_SITE",
        "ESM_SITE",
        "EOIR_SITE",
        "JAMMER_SITE",
        "LAUNCHER_SITE",
        "SHORAD_SITE",
        "COMMAND_BUNKER",
    ]
    dal_weight: float = Field(default=0.0, ge=0.0)
    vuln_class: Literal[
        "NONE",
        "SOFT_RADAR_TRUCK",
        "MEDIUM_VEHICLE",
        "HARDENED_COMMAND_BUNKER",
    ] = "SOFT_RADAR_TRUCK"
    bounding_radius_m: float = Field(default=4.0, gt=0.0)
    mast_height_m: float = Field(default=4.0, ge=0.0)
    radar: RadarConfig | None = None
    esm: EsmConfig | None = None
    eoir: EoirConfig | None = None
    jammer: JammerConfig | None = None
    launcher: LauncherConfig | None = None
    shorad: ShoradConfig | None = None


class UnitCostTable(_StrictModel):
    fixed_wing: float = Field(default=15000.0, ge=0.0)  # notional
    quadcopter: float = Field(default=4000.0, ge=0.0)  # notional
    decoy: float = Field(default=2500.0, ge=0.0)  # notional
    interceptor: float = Field(default=25000.0, ge=0.0)  # notional
    shorad_burst: float = Field(default=800.0, ge=0.0)  # notional
    radar_site: float = Field(default=500000.0, ge=0.0)  # notional
    launcher_site: float = Field(default=200000.0, ge=0.0)  # notional
    shorad_site: float = Field(default=350000.0, ge=0.0)  # notional
    command_bunker: float = Field(default=1000000.0, ge=0.0)  # notional
    jammer_site: float = Field(default=250000.0, ge=0.0)  # notional
    esm_site: float = Field(default=150000.0, ge=0.0)  # notional
    eoir_site: float = Field(default=120000.0, ge=0.0)  # notional


class C2LatencyConfig(_StrictModel):
    mu_log: float = -0.35  # notional
    sigma_log: float = Field(default=0.35, ge=0.0)  # notional
    min_s: float = Field(default=0.2, ge=0.0)
    max_s: float = Field(default=4.0, gt=0.0)


class WcsMode(StrEnum):
    WEAPONS_FREE = "WEAPONS_FREE"
    WEAPONS_TIGHT = "WEAPONS_TIGHT"
    WEAPONS_HOLD = "WEAPONS_HOLD"


class BlueDefenseOrder(_StrictModel):
    sites: list[SiteConfig]
    wcs_interceptor: WcsMode = WcsMode.WEAPONS_FREE
    wcs_shorad: WcsMode = WcsMode.WEAPONS_FREE
    shoot_look_shoot: bool = True
    salvo_cap: int = Field(default=1, ge=1)
    decoy_rcs_threshold_m2: float = Field(default=0.0, ge=0.0)
    ew_priority: str = "comms_first"
    tracker_m: int = Field(default=3, ge=1)
    tracker_n: int = Field(default=5, ge=1)
    c2_latency: C2LatencyConfig = Field(default_factory=C2LatencyConfig)
    interceptor: InterceptorConfig = Field(default_factory=InterceptorConfig)


class RedGroup(_StrictModel):
    name: str
    count: int = Field(ge=1, le=32)
    platform: Literal[
        "AIR_FIXED_WING",
        "AIR_QUADCOPTER",
        "GROUND_WHEELED",
        "GROUND_TRACKED",
    ] = "AIR_FIXED_WING"
    role: Literal["STRIKE", "ISR", "RELAY", "DECOY"] = "STRIKE"
    policy: str = "red.waypoint_strike"
    start_xy_m: tuple[float, float]
    start_alt_m: float = 250.0
    alt_mode: Literal["ASL", "AGL"] = "AGL"
    speed_mps: float = Field(default=35.0, gt=0.0)
    wave_delay_s: float = Field(default=0.0, ge=0.0)
    waypoints_xy_m: list[tuple[float, float]] = Field(default_factory=list)
    warhead_mass_kg: float = Field(default=10.0, ge=0.0)  # notional
    base_rcs_m2: float = Field(default=0.05, gt=0.0)  # notional
    micro_doppler_rcs: float = Field(default=0.0, ge=0.0)  # notional
    bounding_radius_m: float = Field(default=0.8, gt=0.0)  # notional
    emitting_rf: bool = False
    unit_cost: float | None = Field(default=None, ge=0.0)
    policy_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_quad_micro_doppler(self) -> RedGroup:
        if (
            self.platform == "AIR_QUADCOPTER"
            and "micro_doppler_rcs" not in self.model_fields_set
        ):
            self.micro_doppler_rcs = 0.008  # notional
        return self


class RedStrikePlan(_StrictModel):
    groups: list[RedGroup]
    budget_limit: float = Field(default=200000.0, gt=0.0)
    intel_sigma_m: float = Field(default=150.0, ge=0.0)


def validate_red_budget(plan: RedStrikePlan, costs: UnitCostTable) -> float:
    """Compute total Red strike plan cost and enforce ``plan.budget_limit``."""
    total_cost = 0.0
    for group in plan.groups:
        if group.unit_cost is not None:
            unit_cost = float(group.unit_cost)
        elif group.role == "DECOY":
            unit_cost = float(costs.decoy)
        elif group.platform == "AIR_QUADCOPTER":
            unit_cost = float(costs.quadcopter)
        else:
            unit_cost = float(costs.fixed_wing)
        total_cost += unit_cost * float(group.count)

    if total_cost > float(plan.budget_limit) + 1e-9:
        raise ValueError(
            f"Red strike plan total cost {total_cost:.2f} exceeds budget_limit "
            f"{float(plan.budget_limit):.2f}"
        )
    return float(total_cost)


class NegationOrderType(StrEnum):
    ENGAGE_HOLD = "ENGAGE_HOLD"
    SHIFT_EW_SECTOR = "SHIFT_EW_SECTOR"
    SET_WCS = "SET_WCS"
    TOGGLE_RADAR_EMCON = "TOGGLE_RADAR_EMCON"
    RELEASE_RESERVE_WAVE = "RELEASE_RESERVE_WAVE"
    ABORT_MISSION = "ABORT_MISSION"


class NegationOrder(_StrictModel):
    issue_t: float = Field(ge=0.0)
    cognitive_delay_s: float = Field(default=8.0, ge=0.0)
    order_type: NegationOrderType
    target_site: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class SimConfig(_StrictModel):
    dt: float = Field(default=0.02, gt=0.0)
    t_max: float = Field(default=85.0, gt=0.0)
    policy_hz: int = Field(default=10, ge=1)
    record_telemetry: bool = False


class Scenario(_StrictModel):
    name: str = "unnamed"
    description: str = ""
    sim: SimConfig = Field(default_factory=SimConfig)
    terrain: TerrainConfig = Field(default_factory=TerrainConfig)
    wind: WindConfig = Field(default_factory=WindConfig)
    costs: UnitCostTable = Field(default_factory=UnitCostTable)
    blue: BlueDefenseOrder
    red: RedStrikePlan
    negation_orders: list[NegationOrder] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Scenario:
        """Load and strictly validate a Scenario from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def sha256(self) -> str:
        """Compute deterministic SHA-256 hash of canonical JSON representation."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
