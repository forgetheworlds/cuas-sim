"""Milestone M1 architectural, nav-drift isolation, EW determinism, and schema contracts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cuas_sim.command.blue_orders import (
    BlueOrderDistributionConfig,
    sample_blue_order_suite,
)
from cuas_sim.command.observation import build_ownship_obs
from cuas_sim.command.picture import IntentBuffers
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    JammerConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SimConfig,
    SiteConfig,
    TerrainConfig,
    UnitCostTable,
    WcsMode,
    validate_red_budget,
)
from cuas_sim.core.engine import Engine
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import AltMode, PlatformType, Role, Team, WorldState
from cuas_sim.platforms.quadcopter import QuadcopterPlatform


def _make_ew_contract_scenario(
    *,
    t_max: float = 3.6,
    start_x: float = -65.0,
    speed_mps: float = 28.0,
    comms_jam_power_w: float = 0.0,
    gnss_jam_power_w: float = 100.0,
    with_relay_anchor: bool = False,
) -> Scenario:
    groups = [
        RedGroup(
            name="strike_q",
            count=1,
            platform="AIR_QUADCOPTER",
            role="STRIKE",
            policy="red.waypoint_strike",
            start_xy_m=(start_x, 0.0),
            start_alt_m=150.0,
            alt_mode="AGL",
            speed_mps=speed_mps,
            waypoints_xy_m=[(1200.0, 0.0)],
            warhead_mass_kg=0.0,
            emitting_rf=True,
            policy_params={"target_site": "nonexistent", "dive_range_m": 0.0},
        )
    ]
    if with_relay_anchor:
        groups.append(
            RedGroup(
                name="anchor_west",
                count=1,
                platform="AIR_QUADCOPTER",
                role="ISR",
                policy="red.waypoint_strike",
                start_xy_m=(-900.0, 0.0),
                start_alt_m=150.0,
                alt_mode="AGL",
                speed_mps=5.0,
                waypoints_xy_m=[(-900.0, 100.0)],
                warhead_mass_kg=0.0,
                emitting_rf=False,
            )
        )
    return Scenario(
        name="m1_ew_contract",
        sim=SimConfig(dt=0.02, t_max=t_max, policy_hz=10, record_telemetry=False),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
            grid_res_m=500.0,
            ridge_height_m=0.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        ),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            sites=[
                SiteConfig(
                    name="jammer_west",
                    pos_xy_m=(0.0, 0.0),
                    role="JAMMER_SITE",
                    dal_weight=0.5,
                    jammer=JammerConfig(
                        enabled=True,
                        r_max_m=900.0,
                        beamwidth_deg=90.0,
                        azimuth_rad=math.pi,
                        comms_jam_power_w=comms_jam_power_w,
                        gnss_jam_power_w=gnss_jam_power_w,
                        js_threshold_db=3.0,
                        gnss_drift_rate_mps_sqrt=5.0,
                    ),
                ),
                SiteConfig(
                    name="bunker_1",
                    pos_xy_m=(300.0, 0.0),
                    role="COMMAND_BUNKER",
                    dal_weight=0.5,
                ),
            ],
        ),
        red=RedStrikePlan(intel_sigma_m=0.0, groups=groups),
    )


@pytest.mark.contract
def test_nav_drift_isolation_and_jammer_exit_recovery() -> None:
    """GNSS jamming drifts nav_pos exposed by OwnshipObs without corrupting truth pos."""
    sc = _make_ew_contract_scenario(t_max=3.8, start_x=-65.0, speed_mps=28.0)
    compiled = compile_scenario(sc, viewshed_res_m=500.0, traversability_res_m=500.0)
    eng = Engine(compiled, record_telemetry=False)
    eng.reset(master_seed=17)

    rslot = compiled.slot_by_team[int(Team.RED)][0]
    saw_jammed_drift = False
    saw_exit_recovery = False
    max_step_dist = 0.0

    n_ticks = round(sc.sim.t_max / sc.sim.dt)
    for _ in range(n_ticks):
        eng.step()
        st = eng.state
        step_dist = float(np.linalg.norm(st.pos[rslot] - st.prev_pos[rslot]))
        max_step_dist = max(max_step_dist, step_dist)
        drift = float(np.linalg.norm(st.nav_pos[rslot] - st.pos[rslot]))

        if st.pos[rslot, 0] < -15.0 and st.t >= 0.8:
            assert bool(st.gnss_jammed[rslot])
            assert drift > 0.5
            obs = build_ownship_obs(
                [rslot],
                st.nav_pos,
                st.nav_vel,
                st.energy,
                st.rwr_state,
                st.rwr_bearing_rad,
                st.comms_linked,
                st.t,
            )
            assert np.allclose(obs.nav_pos[0], st.nav_pos[rslot], atol=0.0)
            assert not np.allclose(obs.nav_pos[0], st.pos[rslot], atol=0.25)
            saw_jammed_drift = True
        elif st.pos[rslot, 0] > 15.0:
            assert not bool(st.gnss_jammed[rslot])
            assert drift < 2.5
            saw_exit_recovery = True

    assert saw_jammed_drift and saw_exit_recovery
    assert max_step_dist <= (28.0 * sc.sim.dt * 1.15)

    # Platform kinematics invariance: identical intent yields bit-identical truth pos
    plat = QuadcopterPlatform()
    st_clean = WorldState.create()
    st_jammed = WorldState.create()
    for st in (st_clean, st_jammed):
        st.reset()
        st.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_QUADCOPTER,
            role=Role.STRIKE,
            pos=(-100.0, 0.0, 150.0),
            vel=(20.0, 0.0, 0.0),
        )
    st_jammed.gnss_jammed[0] = True
    st_jammed.nav_pos[0] = np.array([400.0, -350.0, 900.0], dtype=np.float64)

    intent = IntentBuffers.create()
    intent.heading_rad[0] = 0.25
    intent.alt_mode[0] = int(AltMode.ASL)
    intent.alt_m[0] = 180.0
    intent.speed_mps[0] = 24.0
    idx = np.array([0], dtype=np.intp)

    plat.reset()
    for _ in range(15):
        plat.step(st_clean, intent, idx, 0.02)
    plat.reset()
    for _ in range(15):
        plat.step(st_jammed, intent, idx, 0.02)

    assert np.array_equal(st_clean.pos[0], st_jammed.pos[0])
    assert not np.allclose(st_jammed.nav_pos[0], st_jammed.pos[0], atol=10.0)


@pytest.mark.contract
def test_jammer_and_ew_determinism() -> None:
    """Identical master_seed reproduces EW states and events; different seeds diverge."""
    sc = _make_ew_contract_scenario(
        t_max=1.5,
        start_x=-250.0,
        speed_mps=25.0,
        comms_jam_power_w=100.0,
        gnss_jam_power_w=100.0,
        with_relay_anchor=True,
    )
    compiled = compile_scenario(sc, viewshed_res_m=500.0, traversability_res_m=500.0)
    rslot = compiled.slot_by_team[int(Team.RED)][0]

    def _run(seed: int):
        eng = Engine(compiled, record_telemetry=False)
        res = eng.run_episode(master_seed=seed)
        return (
            bool(eng.state.comms_linked[rslot]),
            bool(eng.state.gnss_jammed[rslot]),
            eng.state.nav_pos[rslot].copy(),
            res.events,
        )

    comms_a, gnss_a, nav_a, ev_a = _run(42)
    comms_b, gnss_b, nav_b, ev_b = _run(42)
    _, _, nav_c, _ = _run(99)

    assert comms_a == comms_b is False
    assert gnss_a == gnss_b is True
    assert np.array_equal(nav_a, nav_b)
    assert ev_a == ev_b
    assert any(ev["type"] == EventType.JAM_LINK_CUT for ev in ev_a)
    assert any(ev["type"] == EventType.GNSS_DRIFT_ACTIVE for ev in ev_a)
    assert not np.allclose(nav_a, nav_c, atol=1e-3)


@pytest.mark.contract
def test_m1_schema_budget_and_blue_order_contracts() -> None:
    """Quadcopter micro_doppler_rcs default, Red budget validation, and Blue order sampling."""
    q_default = RedGroup(
        name="q_def",
        count=1,
        platform="AIR_QUADCOPTER",
        start_xy_m=(-500.0, 0.0),
    )
    q_zero = RedGroup(
        name="q_zero",
        count=1,
        platform="AIR_QUADCOPTER",
        start_xy_m=(-500.0, 0.0),
        micro_doppler_rcs=0.0,
    )
    q_custom = RedGroup(
        name="q_custom",
        count=1,
        platform="AIR_QUADCOPTER",
        start_xy_m=(-500.0, 0.0),
        micro_doppler_rcs=0.025,
    )
    fw_default = RedGroup(
        name="fw_def",
        count=1,
        platform="AIR_FIXED_WING",
        start_xy_m=(-500.0, 0.0),
    )
    assert q_default.micro_doppler_rcs == pytest.approx(0.008)
    assert q_zero.micro_doppler_rcs == 0.0
    assert q_custom.micro_doppler_rcs == pytest.approx(0.025)
    assert fw_default.micro_doppler_rcs == 0.0

    costs = UnitCostTable()
    plan_ok = RedStrikePlan(
        budget_limit=30000.0,
        groups=[
            RedGroup(name="fw", count=1, platform="AIR_FIXED_WING", start_xy_m=(-500.0, 0.0)),
            RedGroup(name="qd", count=2, platform="AIR_QUADCOPTER", start_xy_m=(-500.0, 100.0)),
            RedGroup(
                name="dc",
                count=2,
                platform="AIR_FIXED_WING",
                role="DECOY",
                start_xy_m=(-500.0, -100.0),
            ),
        ],
    )
    expected_cost = costs.fixed_wing + 2 * costs.quadcopter + 2 * costs.decoy
    assert validate_red_budget(plan_ok, costs) == pytest.approx(expected_cost)

    plan_over = plan_ok.model_copy(update={"budget_limit": expected_cost - 1.0})
    with pytest.raises(ValueError, match="exceeds budget_limit"):
        validate_red_budget(plan_over, costs)

    base_order = BlueDefenseOrder(
        sites=[
            SiteConfig(name="radar_1", pos_xy_m=(400.0, 0.0), role="RADAR_SITE"),
            SiteConfig(
                name="jammer_1",
                pos_xy_m=(450.0, 50.0),
                role="JAMMER_SITE",
                jammer=JammerConfig(enabled=True, azimuth_rad=math.pi),
            ),
            SiteConfig(name="bunker_1", pos_xy_m=(500.0, 0.0), role="COMMAND_BUNKER"),
        ]
    )
    bounds = (-480.0, 480.0, -300.0, 300.0)
    dist_cfg = BlueOrderDistributionConfig(
        site_jitter_m=200.0,
        xy_bounds_m=bounds,
        jitter_command_bunker=False,
    )
    suite_a = sample_blue_order_suite(base_order, n=4, seed=123, dist_cfg=dist_cfg)
    suite_b = sample_blue_order_suite(base_order, n=4, seed=123, dist_cfg=dist_cfg)
    suite_c = sample_blue_order_suite(base_order, n=4, seed=456, dist_cfg=dist_cfg)

    assert [o.model_dump() for o in suite_a] == [o.model_dump() for o in suite_b]
    assert [o.model_dump() for o in suite_a] != [o.model_dump() for o in suite_c]

    xmin, xmax, ymin, ymax = bounds
    for order in suite_a:
        assert isinstance(order, BlueDefenseOrder)
        assert [s.role for s in order.sites] == ["RADAR_SITE", "JAMMER_SITE", "COMMAND_BUNKER"]
        assert order.sites[2].pos_xy_m == (500.0, 0.0)
        for s in order.sites[:2]:
            assert xmin <= s.pos_xy_m[0] <= xmax
            assert ymin <= s.pos_xy_m[1] <= ymax
