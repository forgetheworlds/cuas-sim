"""Pydantic schemas: BlueDefenseOrder, RedStrikePlan, NegationOrder, Costs (SPEC §6.1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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
    platform: Literal["AIR_FIXED_WING", "AIR_QUADCOPTER"] = "AIR_FIXED_WING"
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


class RedStrikePlan(BaseModel):
    platforms: list[RedPlatformSpec] = Field(default_factory=list)
    budget: float = 100_000.0
    emcon: Literal["silent", "intermittent", "radiate"] = "silent"


class NegationOrder(BaseModel):
    kind: Literal[
        "ENGAGE_HOLD", "SHIFT_EW_SECTOR", "SET_WCS", "TOGGLE_RADAR_EMCON", "RELEASE_RESERVE_WAVE", "ABORT_MISSION"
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
