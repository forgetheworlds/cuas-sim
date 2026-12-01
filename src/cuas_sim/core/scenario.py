"""Scenario compilation (seed-independent layout & grids) vs episode reset."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.schemas import LauncherConfig, RedGroup, Scenario, ShoradConfig, SiteConfig
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.state import (
    MAX_SLOTS,
    AltMode,
    PlatformType,
    Role,
    Team,
    VulnClass,
    WorldState,
)
from cuas_sim.terrain.provider import build_terrain
from cuas_sim.terrain.traversability import compute_traversability
from cuas_sim.terrain.viewshed import ViewshedSet

_DEFAULT_VIEWSHED_CACHE = Path(tempfile.gettempdir()) / "cuas_sim_viewshed_cache"

_SITE_COST_ATTR: dict[str, str] = {
    "RADAR_SITE": "radar_site",
    "ESM_SITE": "esm_site",
    "EOIR_SITE": "eoir_site",
    "JAMMER_SITE": "jammer_site",
    "LAUNCHER_SITE": "launcher_site",
    "SHORAD_SITE": "shorad_site",
    "COMMAND_BUNKER": "command_bunker",
}


@dataclass(frozen=True)
class CompiledEntityTemplate:
    """Seed-independent slot blueprint produced during compile_scenario()."""

    slot: int
    team: Team
    platform_type: PlatformType
    role: Role
    name: str
    active_at_start: bool
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    rpy: tuple[float, float, float]
    speed: float
    ammo: int
    base_rcs_m2: float
    micro_doppler_rcs: float
    bounding_radius_m: float
    warhead_mass_kg: float
    unit_cost: float
    vuln_class: VulnClass
    dal_weight: float
    owner_slot: int
    launch_time_s: float
    emitting_rf: bool
    alt_mode: AltMode
    alt_m: float
    policy_name: str
    policy_params: dict[str, Any] = field(default_factory=dict)
    waypoints_xy_m: tuple[tuple[float, float], ...] = ()
    site_config: SiteConfig | None = None


@dataclass(frozen=True)
class CompiledPolicyGroup:
    """Precomputed Red policy binding across a contiguous/fixed tuple of entity slots."""

    name: str
    policy_name: str
    slots: tuple[int, ...]
    alt_mode: AltMode
    alt_m: float
    speed_mps: float
    waypoints_xy_m: tuple[tuple[float, float], ...]
    policy_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompiledScenario:
    """Picklable precompiled scenario artifacts shared across Monte-Carlo episodes."""

    scenario: Scenario
    scenario_hash: str
    entities: list[CompiledEntityTemplate]
    site_slots: dict[str, int]
    slot_by_team: dict[int, list[int]]
    terrain: Any = None
    viewsheds: Any = None
    traversability: Any = None
    blue_site_slots: tuple[int, ...] = ()
    launcher_slots: tuple[int, ...] = ()
    launcher_magazines: dict[int, tuple[int, ...]] = field(default_factory=dict)
    launcher_configs: dict[int, LauncherConfig] = field(default_factory=dict)
    shorad_slots: tuple[int, ...] = ()
    shorad_configs: dict[int, ShoradConfig] = field(default_factory=dict)
    dal_sites: tuple[tuple[int, str, float, float, float], ...] = ()
    total_blue_dal_weight: float = 0.0
    total_red_cost_committed: float = 0.0
    red_policy_groups: tuple[CompiledPolicyGroup, ...] = ()

    def populate_world(self, state: WorldState, rng: RngStreams) -> None:
        """Deterministically reset WorldState and allocate all compiled entity slots."""
        _ = rng
        state.reset()
        for ent in self.entities:
            pos_z = ent.pos[2]
            if self.terrain is not None:
                if ent.alt_mode == AltMode.AGL:
                    pos_z = float(self.terrain.elevation(ent.pos[0], ent.pos[1])) + ent.alt_m
                elif ent.platform_type == PlatformType.STATIC_SITE:
                    pos_z = float(self.terrain.elevation(ent.pos[0], ent.pos[1]))
                elif ent.platform_type == PlatformType.AIR_INTERCEPTOR:
                    pos_z = float(self.terrain.elevation(ent.pos[0], ent.pos[1])) + ent.pos[2]
            pos_arr: NDArray[np.float64] = np.array(
                [ent.pos[0], ent.pos[1], pos_z], dtype=np.float64
            )
            slot = state.allocate(
                team=ent.team,
                platform_type=ent.platform_type,
                role=ent.role,
                name=ent.name,
                active=ent.active_at_start,
                pos=pos_arr,
                vel=ent.vel,
                rpy=ent.rpy,
                speed=ent.speed,
                ammo=ent.ammo,
                base_rcs_m2=ent.base_rcs_m2,
                micro_doppler_rcs=ent.micro_doppler_rcs,
                bounding_radius_m=ent.bounding_radius_m,
                warhead_mass_kg=ent.warhead_mass_kg,
                unit_cost=ent.unit_cost,
                vuln_class=ent.vuln_class,
                dal_weight=ent.dal_weight,
                owner_slot=ent.owner_slot,
                launch_time_s=ent.launch_time_s,
                emitting_rf=ent.emitting_rf,
            )
            if slot != ent.slot:
                raise RuntimeError(f"Slot allocation mismatch: expected {ent.slot}, got {slot}")

    def generate_red_intel(self, rng: RngStreams) -> list[dict[str, Any]]:
        """Generate noisy pre-mission Blue site intel via rng.intel_noise (SPEC §6.1)."""
        sigma = float(self.scenario.red.intel_sigma_m)
        intel_list: list[dict[str, Any]] = []
        for _, name, sx, sy, dal_w in self.dal_sites:
            if sigma > 0.0:
                noise = rng.intel_noise.normal(0.0, sigma, size=2)
                ix = sx + float(noise[0])
                iy = sy + float(noise[1])
            else:
                ix, iy = sx, sy
            iz = float(self.terrain.elevation(ix, iy)) if self.terrain is not None else 0.0
            intel_list.append(
                {
                    "name": name,
                    "pos_enu": np.array([ix, iy, iz], dtype=np.float64),
                    "dal_weight": float(dal_w),
                }
            )
        return intel_list


def _resolve_red_unit_cost(group: RedGroup, scenario: Scenario) -> float:
    if group.unit_cost is not None:
        return float(group.unit_cost)
    if group.role == "DECOY":
        return float(scenario.costs.decoy)
    if group.platform == "AIR_QUADCOPTER":
        return float(scenario.costs.quadcopter)
    return float(scenario.costs.fixed_wing)


def _site_viewshed_mast_height(site: SiteConfig) -> float:
    mast = float(site.mast_height_m)
    if site.radar is not None:
        mast = max(mast, float(site.radar.sensor_mast_height_m))
    if site.esm is not None:
        mast = max(mast, float(site.esm.sensor_mast_height_m))
    if site.eoir is not None:
        mast = max(mast, float(site.eoir.sensor_mast_height_m))
    if site.jammer is not None:
        mast = max(mast, float(site.jammer.sensor_mast_height_m))
    return mast


def compile_scenario(
    scenario: Scenario,
    *,
    viewshed_res_m: float | None = None,
    traversability_res_m: float | None = None,
    cache_dir: Path | str | None = _DEFAULT_VIEWSHED_CACHE,
) -> CompiledScenario:
    """Compile a validated Scenario into a picklable CompiledScenario."""
    terrain = build_terrain(scenario.terrain)
    grid_res = (
        max(25.0, float(scenario.terrain.grid_res_m))
        if viewshed_res_m is None
        else float(viewshed_res_m)
    )
    trav_res = (
        max(25.0, float(scenario.terrain.grid_res_m))
        if traversability_res_m is None
        else float(traversability_res_m)
    )
    traversability = compute_traversability(terrain, grid_res_m=trav_res)

    entities: list[CompiledEntityTemplate] = []
    site_slots: dict[str, int] = {}
    slot_by_team: dict[int, list[int]] = {int(Team.BLUE): [], int(Team.RED): []}
    blue_site_slots_list: list[int] = []
    launcher_slots_list: list[int] = []
    launcher_magazines: dict[int, tuple[int, ...]] = {}
    launcher_configs: dict[int, LauncherConfig] = {}
    shorad_slots_list: list[int] = []
    shorad_configs: dict[int, ShoradConfig] = {}
    dal_sites_list: list[tuple[int, str, float, float, float]] = []
    viewshed_sites: list[tuple[int, float, float, float]] = []
    red_policy_groups_list: list[CompiledPolicyGroup] = []
    next_slot = 0

    def _alloc_idx() -> int:
        nonlocal next_slot
        if next_slot >= MAX_SLOTS:
            raise ValueError(f"Scenario exceeds MAX_SLOTS={MAX_SLOTS} entity slots")
        idx = next_slot
        next_slot += 1
        return idx

    # 1. Blue static sites + launcher interceptor magazine slots
    for site in scenario.blue.sites:
        slot = _alloc_idx()
        site_slots[site.name] = slot
        slot_by_team[int(Team.BLUE)].append(slot)
        blue_site_slots_list.append(slot)

        ammo = 0
        if site.launcher is not None and site.launcher.enabled:
            ammo = site.launcher.ammo
        elif site.shorad is not None and site.shorad.enabled:
            ammo = site.shorad.ammo

        cost_attr = _SITE_COST_ATTR[site.role]
        site_cost = float(getattr(scenario.costs, cost_attr))
        emitting_rf = bool(
            (site.radar is not None and site.radar.enabled)
            or (site.jammer is not None and site.jammer.enabled)
        )

        sx, sy = float(site.pos_xy_m[0]), float(site.pos_xy_m[1])
        viewshed_sites.append((slot, sx, sy, _site_viewshed_mast_height(site)))
        dal_sites_list.append((slot, site.name, sx, sy, float(site.dal_weight)))

        entities.append(
            CompiledEntityTemplate(
                slot=slot,
                team=Team.BLUE,
                platform_type=PlatformType.STATIC_SITE,
                role=Role[site.role],
                name=site.name,
                active_at_start=True,
                pos=(sx, sy, 0.0),
                vel=(0.0, 0.0, 0.0),
                rpy=(0.0, 0.0, 0.0),
                speed=0.0,
                ammo=ammo,
                base_rcs_m2=10.0,
                micro_doppler_rcs=0.0,
                bounding_radius_m=float(site.bounding_radius_m),
                warhead_mass_kg=0.0,
                unit_cost=site_cost,
                vuln_class=VulnClass[site.vuln_class],
                dal_weight=float(site.dal_weight),
                owner_slot=-1,
                launch_time_s=0.0,
                emitting_rf=emitting_rf,
                alt_mode=AltMode.ASL,
                alt_m=0.0,
                policy_name="",
                site_config=site,
            )
        )

        if site.shorad is not None and site.shorad.enabled:
            shorad_slots_list.append(slot)
            shorad_configs[slot] = site.shorad

        if site.launcher is not None and site.launcher.enabled:
            launcher_slots_list.append(slot)
            launcher_configs[slot] = site.launcher
            icfg = scenario.blue.interceptor
            mag_slots: list[int] = []
            for mag_idx in range(site.launcher.ammo):
                mslot = _alloc_idx()
                slot_by_team[int(Team.BLUE)].append(mslot)
                mag_slots.append(mslot)
                entities.append(
                    CompiledEntityTemplate(
                        slot=mslot,
                        team=Team.BLUE,
                        platform_type=PlatformType.AIR_INTERCEPTOR,
                        role=Role.INTERCEPTOR,
                        name=f"{site.name}_int_{mag_idx}",
                        active_at_start=False,
                        pos=(sx, sy, float(site.mast_height_m)),
                        vel=(0.0, 0.0, 0.0),
                        rpy=(0.0, 0.0, 0.0),
                        speed=0.0,
                        ammo=0,
                        base_rcs_m2=0.01,
                        micro_doppler_rcs=0.0,
                        bounding_radius_m=float(icfg.bounding_radius_m),
                        warhead_mass_kg=0.0,
                        unit_cost=float(icfg.unit_cost),
                        vuln_class=VulnClass.NONE,
                        dal_weight=0.0,
                        owner_slot=slot,
                        launch_time_s=0.0,
                        emitting_rf=False,
                        alt_mode=AltMode.ASL,
                        alt_m=0.0,
                        policy_name="blue.interceptor_midcourse",
                    )
                )
            launcher_magazines[slot] = tuple(mag_slots)

    viewsheds = (
        ViewshedSet.from_sites(
            terrain,
            viewshed_sites,
            grid_res_m=grid_res,
            cache_dir=cache_dir,
        )
        if viewshed_sites
        else ViewshedSet({})
    )

    # 2. Red groups
    total_red_cost = 0.0
    for group in scenario.red.groups:
        unit_cost = _resolve_red_unit_cost(group, scenario)
        total_red_cost += unit_cost * group.count
        psi = 0.0
        if group.waypoints_xy_m:
            dx = group.waypoints_xy_m[0][0] - group.start_xy_m[0]
            dy = group.waypoints_xy_m[0][1] - group.start_xy_m[1]
            if dx != 0.0 or dy != 0.0:
                psi = math.atan2(dy, dx)
        vx = float(group.speed_mps) * math.cos(psi)
        vy = float(group.speed_mps) * math.sin(psi)
        perp_x = -math.sin(psi)
        perp_y = math.cos(psi)
        fwd_x = math.cos(psi)
        fwd_y = math.sin(psi)
        active_at_start = group.wave_delay_s <= 0.0
        group_slots: list[int] = []

        center_idx = 0.5 * float(group.count - 1)
        for idx in range(group.count):
            rslot = _alloc_idx()
            slot_by_team[int(Team.RED)].append(rslot)
            group_slots.append(rslot)
            lat_off = (float(idx) - center_idx) * 45.0 if group.count > 1 else 0.0
            trail_off = -abs(float(idx) - center_idx) * 20.0 if group.count > 1 else 0.0
            spawn_x = float(group.start_xy_m[0]) + lat_off * perp_x + trail_off * fwd_x
            spawn_y = float(group.start_xy_m[1]) + lat_off * perp_y + trail_off * fwd_y
            entities.append(
                CompiledEntityTemplate(
                    slot=rslot,
                    team=Team.RED,
                    platform_type=PlatformType[group.platform],
                    role=Role[group.role],
                    name=f"{group.name}_{idx}",
                    active_at_start=active_at_start,
                    pos=(
                        spawn_x,
                        spawn_y,
                        float(group.start_alt_m),
                    ),
                    vel=(vx, vy, 0.0),
                    rpy=(0.0, 0.0, psi),
                    speed=float(group.speed_mps),
                    ammo=0,
                    base_rcs_m2=float(group.base_rcs_m2),
                    micro_doppler_rcs=float(group.micro_doppler_rcs),
                    bounding_radius_m=float(group.bounding_radius_m),
                    warhead_mass_kg=float(group.warhead_mass_kg),
                    unit_cost=unit_cost,
                    vuln_class=VulnClass.NONE,
                    dal_weight=0.0,
                    owner_slot=-1,
                    launch_time_s=float(group.wave_delay_s),
                    emitting_rf=bool(group.emitting_rf),
                    alt_mode=AltMode[group.alt_mode],
                    alt_m=float(group.start_alt_m),
                    policy_name=group.policy,
                    policy_params=dict(group.policy_params),
                    waypoints_xy_m=tuple(group.waypoints_xy_m),
                )
            )

        red_policy_groups_list.append(
            CompiledPolicyGroup(
                name=group.name,
                policy_name=group.policy,
                slots=tuple(group_slots),
                alt_mode=AltMode[group.alt_mode],
                alt_m=float(group.start_alt_m),
                speed_mps=float(group.speed_mps),
                waypoints_xy_m=tuple(group.waypoints_xy_m),
                policy_params=dict(group.policy_params),
            )
        )

    total_dal = sum(w for _, _, _, _, w in dal_sites_list)

    return CompiledScenario(
        scenario=scenario,
        scenario_hash=scenario.sha256(),
        entities=entities,
        site_slots=site_slots,
        slot_by_team=slot_by_team,
        terrain=terrain,
        viewsheds=viewsheds,
        traversability=traversability,
        blue_site_slots=tuple(blue_site_slots_list),
        launcher_slots=tuple(launcher_slots_list),
        launcher_magazines=launcher_magazines,
        launcher_configs=launcher_configs,
        shorad_slots=tuple(shorad_slots_list),
        shorad_configs=shorad_configs,
        dal_sites=tuple(dal_sites_list),
        total_blue_dal_weight=float(total_dal),
        total_red_cost_committed=float(total_red_cost),
        red_policy_groups=tuple(red_policy_groups_list),
    )
