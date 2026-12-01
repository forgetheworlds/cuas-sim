"""Epistemic LHS/Sobol sampling, tactic parameterization, and fast CompiledScenario reuse."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import qmc

from cuas_sim.command.schemas import LauncherConfig, RedGroup, Scenario, SiteConfig, TerrainConfig
from cuas_sim.core.scenario import (
    _DEFAULT_VIEWSHED_CACHE,
    _SITE_COST_ATTR,
    CompiledEntityTemplate,
    CompiledPolicyGroup,
    CompiledScenario,
    _resolve_red_unit_cost,
    _site_viewshed_mast_height,
)
from cuas_sim.core.state import MAX_SLOTS, AltMode, PlatformType, Role, Team, VulnClass
from cuas_sim.doe.schemas import EpistemicFactorRanges, TacticSpec
from cuas_sim.terrain.provider import build_terrain
from cuas_sim.terrain.traversability import compute_traversability
from cuas_sim.terrain.viewshed import ViewshedSet

EPISTEMIC_FACTOR_NAMES: tuple[str, ...] = (
    "clutter_agl_m",
    "notch_mps",
    "base_rcs_m2",
    "c2_latency_mu",
    "terrain_roughness_m",
    "wind_mps",
)


@dataclass(frozen=True)
class EpistemicSample:
    """Single draw in the 6-D epistemic parameter space (SPEC §8.3)."""

    index: int
    clutter_agl_m: float
    notch_mps: float
    base_rcs_m2: float
    c2_latency_mu: float
    terrain_roughness_m: float
    wind_mps: float

    def to_dict(self) -> dict[str, Any]:
        """Return plain JSON-serializable dict representation."""
        return {
            "index": int(self.index),
            "clutter_agl_m": float(self.clutter_agl_m),
            "notch_mps": float(self.notch_mps),
            "base_rcs_m2": float(self.base_rcs_m2),
            "c2_latency_mu": float(self.c2_latency_mu),
            "terrain_roughness_m": float(self.terrain_roughness_m),
            "wind_mps": float(self.wind_mps),
        }


def generate_epistemic_samples(
    factors: EpistemicFactorRanges,
    n_samples: int,
    method: Literal["lhs", "sobol"] = "lhs",
    seed: int = 101,
) -> list[EpistemicSample]:
    """Generate quasi-Monte-Carlo epistemic samples via SciPy LHS or Sobol."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    dim = len(EPISTEMIC_FACTOR_NAMES)
    if method == "lhs":
        sampler = qmc.LatinHypercube(d=dim, seed=int(seed))
        unit = sampler.random(n=int(n_samples))
    elif method == "sobol":
        sampler = qmc.Sobol(d=dim, scramble=True, seed=int(seed))
        is_pow2 = (n_samples & (n_samples - 1)) == 0
        if is_pow2:
            m = int(round(math.log2(n_samples)))
            unit = sampler.random_base2(m=m)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                unit = sampler.random(n=int(n_samples))
    else:
        raise ValueError(f"Unsupported epistemic sampling method: {method!r}")

    lows = np.array([getattr(factors, k).low for k in EPISTEMIC_FACTOR_NAMES], dtype=np.float64)
    highs = np.array([getattr(factors, k).high for k in EPISTEMIC_FACTOR_NAMES], dtype=np.float64)
    scaled = lows[None, :] + unit * (highs - lows)[None, :]

    samples: list[EpistemicSample] = []
    for i in range(int(n_samples)):
        row = scaled[i]
        samples.append(
            EpistemicSample(
                index=i,
                clutter_agl_m=float(row[0]),
                notch_mps=float(row[1]),
                base_rcs_m2=float(row[2]),
                c2_latency_mu=float(row[3]),
                terrain_roughness_m=float(row[4]),
                wind_mps=float(row[5]),
            )
        )
    return samples


def apply_epistemic_sample(
    scenario: Scenario,
    sample: EpistemicSample,
    *,
    base_rcs_mode: Literal["strike_override", "scale"] = "strike_override",
    wind_dir_deg: float = 180.0,
    ref_base_rcs_m2: float | None = None,
) -> Scenario:
    """Apply an EpistemicSample onto a deep-copied Scenario without mutating the input."""
    sc = scenario.model_copy(deep=True)
    sc.terrain.roughness_m = float(sample.terrain_roughness_m)

    wind_rad = math.radians(float(wind_dir_deg))
    w_mag = float(sample.wind_mps)
    sc.wind.enabled = bool(w_mag > 0.0 or sc.wind.enabled)
    sc.wind.mean_xy_mps = (w_mag * math.cos(wind_rad), w_mag * math.sin(wind_rad))

    sc.blue.c2_latency.mu_log = float(sample.c2_latency_mu)
    for site in sc.blue.sites:
        if site.radar is not None:
            site.radar.clutter_agl_m = float(sample.clutter_agl_m)
            site.radar.notch_mps = float(sample.notch_mps)

    if base_rcs_mode == "scale":
        ref = float(ref_base_rcs_m2) if (ref_base_rcs_m2 and ref_base_rcs_m2 > 0.0) else None
        if ref is None:
            for grp in sc.red.groups:
                if grp.role != "DECOY":
                    ref = float(grp.base_rcs_m2)
                    break
        factor = float(sample.base_rcs_m2) / max(ref or 0.06, 1e-6)
        for grp in sc.red.groups:
            grp.base_rcs_m2 = max(1e-4, float(grp.base_rcs_m2) * factor)
    else:
        for grp in sc.red.groups:
            if grp.role != "DECOY":
                grp.base_rcs_m2 = float(sample.base_rcs_m2)

    return sc


def apply_tactic_to_scenario(
    scenario: Scenario,
    tactic: TacticSpec,
    params: dict[str, float] | None = None,
) -> Scenario:
    """Apply a TacticSpec and tuned continuous parameters onto a deep-copied Scenario."""
    sc = scenario.model_copy(deep=True)
    if tactic.red is not None:
        sc.red = tactic.red.model_copy(deep=True)
    else:
        for grp in sc.red.groups:
            ov = tactic.group_overrides.get(grp.name)
            if ov:
                merged = grp.model_dump(mode="python")
                for k, v in ov.items():
                    if k == "policy_params" and isinstance(v, dict):
                        pp = dict(merged.get("policy_params", {}))
                        pp.update(v)
                        merged["policy_params"] = pp
                    else:
                        merged[k] = v
                updated = RedGroup.model_validate(merged)
                idx = sc.red.groups.index(grp)
                sc.red.groups[idx] = updated
            elif grp.role == "STRIKE" and not tactic.group_overrides:
                grp.policy = tactic.policy

    if params:
        spec_by_name = {p.name: p for p in tactic.tunable_params}
        for pname, pval in params.items():
            spec = spec_by_name.get(pname)
            target = spec.target if spec is not None else "policy_param"
            allowed_names = (
                set(spec.group_names)
                if (spec is not None and spec.group_names)
                else set()
            )

            matched = [
                g for g in sc.red.groups if (not allowed_names or g.name in allowed_names)
            ]
            if not allowed_names:
                policy_matched = [g for g in matched if g.policy == tactic.policy]
                if policy_matched:
                    matched = policy_matched

            for grp in matched:
                if target == "group_field":
                    setattr(grp, pname, float(pval))
                else:
                    grp.policy_params[pname] = float(pval)

    return sc


def _terrain_cache_key(cfg: TerrainConfig, trav_res_m: float) -> str:
    payload = {
        "terrain": cfg.model_dump(mode="json"),
        "trav_res_m": round(float(trav_res_m), 4),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _viewshed_cache_key(
    terrain_key: str,
    sites: list[SiteConfig],
    viewshed_res_m: float,
) -> str:
    site_sig: list[dict[str, Any]] = []
    next_slot = 0
    for s in sites:
        slot = next_slot
        launcher_enabled = bool(s.launcher is not None and s.launcher.enabled)
        launcher_ammo = int(s.launcher.ammo) if launcher_enabled else 0
        next_slot += 1 + launcher_ammo
        site_sig.append(
            {
                "slot": slot,
                "name": s.name,
                "role": s.role,
                "pos_xy_m": [round(float(s.pos_xy_m[0]), 3), round(float(s.pos_xy_m[1]), 3)],
                "mast_h": round(_site_viewshed_mast_height(s), 3),
                "launcher_enabled": launcher_enabled,
                "launcher_ammo": launcher_ammo,
                "radar_enabled": bool(s.radar is not None and s.radar.enabled),
                "esm_enabled": bool(s.esm is not None and s.esm.enabled),
                "eoir_enabled": bool(s.eoir is not None and s.eoir.enabled),
                "jammer_enabled": bool(s.jammer is not None and s.jammer.enabled),
                "shorad_enabled": bool(s.shorad is not None and s.shorad.enabled),
            }
        )
    payload = {
        "terrain_key": terrain_key,
        "viewshed_res_m": round(float(viewshed_res_m), 4),
        "sites": site_sig,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class ScenarioCompileCache:
    """In-memory cache reusing TerrainProvider, TraversabilityGrid, and ViewshedSet."""

    def __init__(self) -> None:
        self.terrain_cache: dict[str, tuple[Any, Any]] = {}
        self.viewshed_cache: dict[str, ViewshedSet] = {}
        self.terrain_hits: int = 0
        self.viewshed_hits: int = 0
        self.compiles: int = 0

    def seed_from(
        self,
        compiled: CompiledScenario,
        *,
        viewshed_res_m: float | None = None,
        traversability_res_m: float | None = None,
    ) -> None:
        """Pre-populate cache entries from an existing base CompiledScenario."""
        sc = compiled.scenario
        grid_res = (
            max(25.0, float(sc.terrain.grid_res_m))
            if viewshed_res_m is None
            else float(viewshed_res_m)
        )
        trav_res = (
            max(25.0, float(sc.terrain.grid_res_m))
            if traversability_res_m is None
            else float(traversability_res_m)
        )
        tkey = _terrain_cache_key(sc.terrain, trav_res)
        if compiled.terrain is not None and compiled.traversability is not None:
            self.terrain_cache[tkey] = (compiled.terrain, compiled.traversability)
        if compiled.viewsheds is not None:
            vkey = _viewshed_cache_key(tkey, sc.blue.sites, grid_res)
            self.viewshed_cache[vkey] = compiled.viewsheds


def compile_with_reuse(
    scenario: Scenario,
    cache: ScenarioCompileCache | None = None,
    *,
    base_compiled: CompiledScenario | None = None,
    viewshed_res_m: float | None = None,
    traversability_res_m: float | None = None,
    disk_cache_dir: Path | str | None = _DEFAULT_VIEWSHED_CACHE,
) -> CompiledScenario:
    """Compile Scenario while reusing terrain & viewsheds whenever geometry is unchanged."""
    if cache is None:
        cache = ScenarioCompileCache()
    if base_compiled is not None:
        cache.seed_from(
            base_compiled,
            viewshed_res_m=viewshed_res_m,
            traversability_res_m=traversability_res_m,
        )

    cache.compiles += 1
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

    tkey = _terrain_cache_key(scenario.terrain, trav_res)
    if tkey in cache.terrain_cache:
        terrain, traversability = cache.terrain_cache[tkey]
        cache.terrain_hits += 1
    else:
        terrain = build_terrain(scenario.terrain)
        traversability = compute_traversability(terrain, grid_res_m=trav_res)
        cache.terrain_cache[tkey] = (terrain, traversability)

    entities: list[CompiledEntityTemplate] = []
    site_slots: dict[str, int] = {}
    slot_by_team: dict[int, list[int]] = {int(Team.BLUE): [], int(Team.RED): []}
    blue_site_slots_list: list[int] = []
    launcher_slots_list: list[int] = []
    launcher_magazines: dict[int, tuple[int, ...]] = {}
    launcher_configs: dict[int, LauncherConfig] = {}
    shorad_slots_list: list[int] = []
    shorad_configs: dict[int, Any] = {}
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

    vkey = _viewshed_cache_key(tkey, scenario.blue.sites, grid_res)
    if vkey in cache.viewshed_cache:
        viewsheds = cache.viewshed_cache[vkey]
        cache.viewshed_hits += 1
    else:
        viewsheds = (
            ViewshedSet.from_sites(
                terrain,
                viewshed_sites,
                grid_res_m=grid_res,
                cache_dir=disk_cache_dir,
            )
            if viewshed_sites
            else ViewshedSet({})
        )
        cache.viewshed_cache[vkey] = viewsheds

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
                    pos=(spawn_x, spawn_y, float(group.start_alt_m)),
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
    compiled_fields = {f.name for f in fields(CompiledScenario)}
    kwargs: dict[str, Any] = {
        "scenario": scenario,
        "scenario_hash": scenario.sha256(),
        "entities": entities,
        "site_slots": site_slots,
        "slot_by_team": slot_by_team,
        "terrain": terrain,
        "viewsheds": viewsheds,
        "traversability": traversability,
        "blue_site_slots": tuple(blue_site_slots_list),
        "launcher_slots": tuple(launcher_slots_list),
        "launcher_magazines": launcher_magazines,
        "launcher_configs": launcher_configs,
        "dal_sites": tuple(dal_sites_list),
        "total_blue_dal_weight": float(total_dal),
        "total_red_cost_committed": float(total_red_cost),
        "red_policy_groups": tuple(red_policy_groups_list),
    }
    if "shorad_slots" in compiled_fields:
        kwargs["shorad_slots"] = tuple(shorad_slots_list)
    if "shorad_configs" in compiled_fields:
        kwargs["shorad_configs"] = shorad_configs
    return CompiledScenario(**kwargs)
