"""Verification tests for v2 mid-air collisions, deconfliction, ISR events, and EMCON."""

from __future__ import annotations

import numpy as np
import pytest

from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SimConfig,
    SiteConfig,
    TerrainConfig,
    WcsMode,
    WindConfig,
)
from cuas_sim.core.engine import Engine
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import Team
from cuas_sim.systems.comms_ew import CommsEwSystem


def _flat_terrain() -> TerrainConfig:
    return TerrainConfig(
        kind="parametric",
        bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
        grid_res_m=300.0,
        ridge_height_m=0.0,
        flank_slope=0.0,
        roughness_m=0.0,
        terrain_seed=1,
    )


@pytest.mark.vv
def test_midair_collision_swept_cpa_destroys_both_drones() -> None:
    """Two head-on same-team drones intersect via swept CPA and emit MIDAIR_COLLISION."""
    sc = Scenario(
        name="vv_midair_headon",
        sim=SimConfig(dt=0.02, t_max=5.0, policy_hz=10, record_telemetry=True),
        terrain=_flat_terrain(),
        wind=WindConfig(enabled=False),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            sites=[SiteConfig(name="bunker_1", pos_xy_m=(1200.0, 900.0), role="COMMAND_BUNKER")],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="west_runner",
                    count=1,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-200.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=50.0,
                    waypoints_xy_m=[(300.0, 0.0), (400.0, 0.0)],
                    warhead_mass_kg=0.0,
                    bounding_radius_m=1.2,
                    policy_params={
                        "target_site": "none",
                        "dive_range_m": 0.0,
                        "deconflict": False,
                        "waypoint_radius_m": 20.0,
                    },
                ),
                RedGroup(
                    name="east_runner",
                    count=1,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(200.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=50.0,
                    waypoints_xy_m=[(-300.0, 0.0), (-400.0, 0.0)],
                    warhead_mass_kg=0.0,
                    bounding_radius_m=1.2,
                    policy_params={
                        "target_site": "none",
                        "dive_range_m": 0.0,
                        "deconflict": False,
                        "waypoint_radius_m": 20.0,
                    },
                ),
            ],
        ),
    )
    compiled = compile_scenario(sc, viewshed_res_m=300.0, traversability_res_m=300.0)
    eng = Engine(compiled, record_telemetry=True)
    res = eng.run_episode(master_seed=1)

    red_slots = compiled.slot_by_team[int(Team.RED)]
    assert all(not bool(eng.state.alive[s]) for s in red_slots)

    mac_impacts = [
        ev for ev in res.events
        if ev.get("type") == EventType.DIRECT_IMPACT and ev.get("cause") == "MIDAIR_COLLISION"
    ]
    mac_destroyed = [
        ev for ev in res.events
        if ev.get("type") == EventType.ENTITY_DESTROYED and ev.get("cause") == "MIDAIR_COLLISION"
    ]
    assert len(mac_impacts) == 1
    assert len(mac_destroyed) == 2


@pytest.mark.vv
def test_formation_separation_prevents_friendly_wave_collisions() -> None:
    """Multi-drone Red strike wave maintains separation and suffers zero mid-air collisions."""
    sc = Scenario(
        name="vv_formation_deconflict",
        sim=SimConfig(dt=0.02, t_max=20.0, policy_hz=10, record_telemetry=False),
        terrain=_flat_terrain(),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            sites=[SiteConfig(name="bunker_1", pos_xy_m=(1200.0, 900.0), role="COMMAND_BUNKER")],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="wave_6",
                    count=6,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-900.0, 0.0),
                    start_alt_m=220.0,
                    alt_mode="AGL",
                    speed_mps=45.0,
                    waypoints_xy_m=[(-200.0, 0.0), (300.0, 0.0)],
                    warhead_mass_kg=0.0,
                    bounding_radius_m=1.0,
                    policy_params={"target_site": "none", "dive_range_m": 0.0},
                )
            ],
        ),
    )
    compiled = compile_scenario(sc, viewshed_res_m=300.0, traversability_res_m=300.0)
    eng = Engine(compiled, record_telemetry=False)
    eng.reset(master_seed=3)

    red_slots = compiled.slot_by_team[int(Team.RED)]
    min_pair_dist = float("inf")
    n_ticks = round(sc.sim.t_max / sc.sim.dt)
    for _ in range(n_ticks):
        eng.step()
        pos = eng.state.pos[red_slots]
        for i in range(len(red_slots)):
            for j in range(i + 1, len(red_slots)):
                d = float(np.linalg.norm(pos[i] - pos[j]))
                if d < min_pair_dist:
                    min_pair_dist = d

    events = eng.events.to_list()
    assert not any(ev.get("cause") == "MIDAIR_COLLISION" for ev in events)
    assert all(bool(eng.state.alive[s]) for s in red_slots)
    assert min_pair_dist > 5.0


@pytest.mark.vv
def test_emcon_loophole_closed_for_relay_and_isr() -> None:
    """RELAY and ISR require emitting_rf=True to forward comms or downlink ISR fixes."""

    def _run_relay(*, relay_emits: bool) -> bool:
        sc = Scenario(
            name="vv_emcon_relay",
            sim=SimConfig(dt=0.02, t_max=0.6, policy_hz=10, record_telemetry=False),
            terrain=TerrainConfig(
                kind="parametric",
                bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
                grid_res_m=150.0,
                ridge_x_m=0.0,
                ridge_height_m=450.0,
                valley_width_m=180.0,
                flank_slope=0.0,
                roughness_m=0.0,
                terrain_seed=1,
            ),
            blue=BlueDefenseOrder(
                wcs_interceptor=WcsMode.WEAPONS_HOLD,
                wcs_shorad=WcsMode.WEAPONS_HOLD,
                sites=[SiteConfig(name="bunker_1", pos_xy_m=(1200.0, 0.0), role="COMMAND_BUNKER")],
            ),
            red=RedStrikePlan(
                intel_sigma_m=0.0,
                groups=[
                    RedGroup(
                        name="strike_east",
                        count=1,
                        platform="AIR_QUADCOPTER",
                        role="STRIKE",
                        policy="red.waypoint_strike",
                        start_xy_m=(500.0, 0.0),
                        start_alt_m=80.0,
                        alt_mode="AGL",
                        speed_mps=5.0,
                        waypoints_xy_m=[(600.0, 0.0)],
                        warhead_mass_kg=0.0,
                        emitting_rf=True,
                    ),
                    RedGroup(
                        name="gcs_anchor",
                        count=1,
                        platform="AIR_QUADCOPTER",
                        role="ISR",
                        policy="red.waypoint_strike",
                        start_xy_m=(-800.0, 0.0),
                        start_alt_m=80.0,
                        alt_mode="AGL",
                        speed_mps=5.0,
                        waypoints_xy_m=[(-800.0, 50.0)],
                        warhead_mass_kg=0.0,
                        emitting_rf=False,
                    ),
                    RedGroup(
                        name="relay_hi",
                        count=1,
                        platform="AIR_QUADCOPTER",
                        role="RELAY",
                        policy="red.waypoint_strike",
                        start_xy_m=(0.0, 0.0),
                        start_alt_m=700.0,
                        alt_mode="ASL",
                        speed_mps=5.0,
                        waypoints_xy_m=[(0.0, 50.0)],
                        warhead_mass_kg=0.0,
                        emitting_rf=relay_emits,
                    ),
                ],
            ),
        )
        compiled = compile_scenario(sc, viewshed_res_m=150.0, traversability_res_m=150.0)
        eng = Engine(
            compiled,
            record_telemetry=False,
            stages={"comms_ew": CommsEwSystem(compiled, enable_friis=True)},
        )
        eng.run_episode(master_seed=1)
        return bool(eng.state.comms_linked[compiled.slot_by_team[int(Team.RED)][0]])

    assert not _run_relay(relay_emits=False)
    assert _run_relay(relay_emits=True)

    def _run_isr(*, isr_emits: bool) -> tuple[list[dict], float]:
        sc = Scenario(
            name="vv_emcon_isr",
            sim=SimConfig(dt=0.02, t_max=1.5, policy_hz=10, record_telemetry=False),
            terrain=_flat_terrain(),
            blue=BlueDefenseOrder(
                wcs_interceptor=WcsMode.WEAPONS_HOLD,
                wcs_shorad=WcsMode.WEAPONS_HOLD,
                sites=[SiteConfig(name="bunker_1", pos_xy_m=(0.0, 0.0), role="COMMAND_BUNKER")],
            ),
            red=RedStrikePlan(
                intel_sigma_m=300.0,
                groups=[
                    RedGroup(
                        name="isr_1",
                        count=1,
                        platform="AIR_QUADCOPTER",
                        role="ISR",
                        policy="red.isr_orbit",
                        start_xy_m=(-800.0, 0.0),
                        start_alt_m=300.0,
                        alt_mode="AGL",
                        speed_mps=20.0,
                        waypoints_xy_m=[(-800.0, 0.0)],
                        warhead_mass_kg=0.0,
                        emitting_rf=isr_emits,
                    )
                ],
            ),
        )
        compiled = compile_scenario(sc, viewshed_res_m=300.0, traversability_res_m=300.0)
        eng = Engine(compiled, record_telemetry=False)
        res = eng.run_episode(master_seed=7)
        isr_evs = [
            ev for ev in res.events
            if ev.get("type") == EventType.DETECT and ev.get("sensor") == "ISR_EOIR"
        ]
        err_xy = float(np.linalg.norm(eng.ctx.red_intel[0].pos_enu[:2] - np.array([0.0, 0.0])))
        return isr_evs, err_xy

    silent_evs, _ = _run_isr(isr_emits=False)
    loud_evs, loud_err_xy = _run_isr(isr_emits=True)
    assert len(silent_evs) == 0
    assert len(loud_evs) >= 1
    assert loud_err_xy < 25.0
