"""Concise M4 integration tests: PettingZoo ParallelEnv, UGVs & 2D A*, Adaptive Blue."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

import cuas_sim.policies  # noqa: F401
from cuas_sim.command.adaptive_blue import BlueNegationAdvisor, optimize_blue_defense_order
from cuas_sim.command.picture import EsmBearing, IntentBuffers, TacticalPicture
from cuas_sim.command.schemas import (
    NegationOrder,
    NegationOrderType,
    Scenario,
    TerrainConfig,
    WcsMode,
)
from cuas_sim.core.coords import rpy_to_matrix
from cuas_sim.core.engine import Engine
from cuas_sim.core.events import EventType
from cuas_sim.core.registries import get_policy, list_policies
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import MAX_SLOTS, PlatformType, WorldState
from cuas_sim.platforms.ugv import (
    DEFAULT_TRACKED_UGV_PARAMS,
    DEFAULT_WHEELED_UGV_PARAMS,
    TrackedUgvPlatform,
    WheeledUgvPlatform,
)
from cuas_sim.policies.baselines import BlueUgvPatrolPolicy, RedUgvAstarPolicy
from cuas_sim.rl.pettingzoo_env import CuasParallelEnv, run_ppo_smoke
from cuas_sim.terrain.provider import GridTerrain, ParametricMountainTerrain
from cuas_sim.terrain.traversability import astar_route, compute_traversability

pytestmark = pytest.mark.rl

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pettingzoo_parallel_api_and_ppo_smoke() -> None:
    """Verify PettingZoo ParallelEnv API compliance, truth isolation, and PPO smoke update."""
    parallel_api_test(CuasParallelEnv(), num_cycles=50)
    tier2_path = _REPO_ROOT / "scenarios" / "gauntlet" / "tier2_layered_fortress.yaml"
    parallel_api_test(CuasParallelEnv(tier2_path, control_blue=True), num_cycles=30)

    # Truth isolation: perturbing WorldState.pos must not alter RL observations
    env = CuasParallelEnv()
    obs0, _ = env.reset(seed=7)
    slot0 = env._agent_to_slot[env.agents[0]]
    env.engine.state.pos[slot0] += np.array([500.0, -500.0, 100.0], dtype=np.float64)
    obs1 = env._build_observations(env.agents)
    for agent in env.agents:
        assert np.array_equal(obs0[agent], obs1[agent])

    smoke = run_ppo_smoke(episodes=2, max_cycles=40, seed=42)
    assert smoke["episodes"] == 2
    assert smoke["samples"] > 0
    assert smoke["weights_finite"] is True
    assert smoke["weights_changed"] is True


def test_ugv_terrain_clamp_zero_cfit_and_astar() -> None:
    """Verify UGV terrain clamping, surface-normal orientation, zero CFIT, cost scaling & A*."""
    registered = set(list_policies())
    assert {"red.ugv_astar", "blue.ugv_patrol"}.issubset(registered)
    assert get_policy("red.ugv_astar") is RedUgvAstarPolicy
    assert get_policy("blue.ugv_patrol") is BlueUgvPatrolPolicy

    # 1. Parametric mountain terrain clamping, surface-normal alignment, and zero air CFIT
    terrain = ParametricMountainTerrain(TerrainConfig())
    trav = compute_traversability(terrain, grid_res_m=25.0)
    ugv_w = WheeledUgvPlatform()
    ugv_t = TrackedUgvPlatform()

    state = WorldState.create()
    intent = IntentBuffers.create()
    for slot, ptype, x, y in (
        (0, PlatformType.GROUND_WHEELED, -1200.0, -400.0),
        (1, PlatformType.GROUND_TRACKED, -1100.0, 300.0),
    ):
        state.alive[slot] = True
        state.active[slot] = True
        state.platform_type[slot] = int(ptype)
        state.pos[slot] = [x, y, terrain.elevation(x, y) + 0.5]
        state.prev_pos[slot] = state.pos[slot]
        state.nav_pos[slot] = state.pos[slot]
        state.energy[slot] = np.float32(1.0)
        intent.heading_rad[slot] = 0.25
        intent.speed_mps[slot] = 12.0

    for _ in range(25):
        ugv_w.step(
            state, intent, np.array([0], dtype=np.intp), 0.02, terrain=terrain, traversability=trav
        )
        ugv_t.step(
            state, intent, np.array([1], dtype=np.intp), 0.02, terrain=terrain, traversability=trav
        )

    for slot, params in ((0, DEFAULT_WHEELED_UGV_PARAMS), (1, DEFAULT_TRACKED_UGV_PARAMS)):
        x, y, z = state.pos[slot]
        assert z == pytest.approx(terrain.elevation(x, y) + params.chassis_height_m, abs=1e-6)
        assert bool(state.terrain_contact[slot]) is False
        r_mat = rpy_to_matrix(state.rpy[slot])
        assert np.allclose(r_mat[:, 2], terrain.surface_normal(x, y), atol=1e-5)

    # 2. 1/cost speed scaling & cliff boundary arrest on controlled GridTerrain
    xs = np.linspace(-200.0, 200.0, 41)
    ys = np.linspace(-200.0, 200.0, 41)
    xx, _ = np.meshgrid(xs, ys, indexing="ij")
    # Flat for x <= -20, gentle 12 deg ramp for -20..60, steep >45 deg cliff for x > 60
    elev = np.where(
        xx <= -20.0,
        0.0,
        np.where(xx <= 60.0, 0.2125 * (xx + 20.0), 17.0 + 1.5 * (xx - 60.0)),
    )
    ramp_terrain = GridTerrain(elev, (-200.0, 200.0, -200.0, 200.0))
    ramp_trav = compute_traversability(ramp_terrain, grid_res_m=10.0)

    def _run_ramp(start_x: float, n_ticks: int = 250) -> tuple[float, float]:
        st = WorldState.create()
        it = IntentBuffers.create()
        st.alive[0] = True
        st.active[0] = True
        st.energy[0] = np.float32(1.0)
        st.pos[0] = [start_x, 0.0, ramp_terrain.elevation(start_x, 0.0) + 0.5]
        st.prev_pos[0] = st.pos[0]
        st.nav_pos[0] = st.pos[0]
        it.heading_rad[0] = 0.0
        it.speed_mps[0] = 10.0
        mod = WheeledUgvPlatform()
        for _ in range(n_ticks):
            mod.step(
                st,
                it,
                np.array([0], dtype=np.intp),
                0.02,
                terrain=ramp_terrain,
                traversability=ramp_trav,
            )
        return float(st.speed[0]), float(st.pos[0, 0])

    flat_speed, _ = _run_ramp(-150.0, n_ticks=250)
    slope_speed, _ = _run_ramp(-10.0, n_ticks=250)
    cliff_speed, cliff_x = _run_ramp(50.0, n_ticks=150)
    expected_cost = ramp_trav.cost_at(10.0, 0.0, tracked=False)
    assert expected_cost > 1.05
    assert flat_speed == pytest.approx(10.0, abs=0.2)
    assert slope_speed < flat_speed
    assert slope_speed == pytest.approx(10.0 / expected_cost, rel=0.12)
    assert cliff_speed == 0.0
    assert cliff_x < 65.0

    # 3. 2D A* mountain detour: route must detour around steep central mountain peak
    m_xs = np.linspace(-400.0, 400.0, 41)
    m_ys = np.linspace(-400.0, 400.0, 41)
    m_xx, m_yy = np.meshgrid(m_xs, m_ys, indexing="ij")
    m_elev = 260.0 * np.exp(-(m_xx**2 + m_yy**2) / (2.0 * 110.0**2))
    peak_terrain = GridTerrain(m_elev, (-400.0, 400.0, -400.0, 400.0))
    peak_trav = compute_traversability(peak_terrain, grid_res_m=20.0)
    assert not peak_trav.is_passable(40.0, 0.0, tracked=False)
    route = astar_route(peak_trav, (-300.0, 0.0), (300.0, 0.0), tracked=False, smooth=True)
    assert len(route) >= 3
    for wx, wy in route:
        assert peak_trav.is_passable(wx, wy, tracked=False)
    assert max(abs(wy) for _, wy in route) > 120.0

    tracked_route = astar_route(trav, (-1800.0, 0.0), (1200.0, 0.0), tracked=True, smooth=True)
    assert all(trav.is_passable(wx, wy, tracked=True) for wx, wy in tracked_route)

    # 4. End-to-end Engine step with RedUgvAstarPolicy
    sc = Scenario.from_yaml(_REPO_ROOT / "scenarios" / "m0_demo.yaml")
    sc.sim.t_max = 10.0
    sc.red.groups = [
        sc.red.groups[0].model_copy(
            update={
                "name": "ugv_scouts",
                "count": 1,
                "platform": PlatformType.GROUND_WHEELED.name,
                "role": "ISR",
                "policy": "red.ugv_astar",
                "start_xy_m": (-1600.0, -400.0),
                "start_alt_m": 0.5,
                "alt_mode": "AGL",
                "speed_mps": 12.0,
                "waypoints_xy_m": [(-1200.0, -350.0), (-900.0, -300.0)],
                "warhead_mass_kg": 0.0,
                "policy_params": {},
            }
        )
    ]
    eng = Engine(compile_scenario(sc))
    res = eng.run_episode(master_seed=42)
    rslot = eng.compiled.slot_by_team[1][0]
    rx, ry, rz = eng.state.pos[rslot]
    assert rx > -1600.0
    assert rz == pytest.approx(eng.compiled.terrain.elevation(rx, ry) + 0.5, abs=1e-5)
    assert not any(ev.get("type") == EventType.CFIT.value for ev in res.events)


def test_adaptive_blue_and_command_by_negation() -> None:
    """Verify delayed CommandByNegation comms gating, BlueNegationAdvisor, and Blue search."""
    # 1. BlueNegationAdvisor cognitive delay bounds [5.0, 15.0] s and picture-only cueing
    with pytest.raises(ValueError, match="cognitive_delay_s"):
        BlueNegationAdvisor(cognitive_delay_s=4.5)
    with pytest.raises(ValueError, match="cognitive_delay_s"):
        BlueNegationAdvisor(cognitive_delay_s=15.5)

    sc = Scenario.from_yaml(_REPO_ROOT / "scenarios" / "m0_demo.yaml")
    sc.sim.t_max = 12.0
    compiled = compile_scenario(sc)
    advisor = BlueNegationAdvisor(
        cognitive_delay_s=6.0, decoy_track_threshold=1, esm_bearing_threshold=1
    )
    pic = TacticalPicture(
        t_published=2.0,
        track_id=np.array([1], dtype=np.int32),
        pos=np.array([[100.0, 0.0, 200.0]], dtype=np.float64),
        vel=np.array([[30.0, 0.0, 0.0]], dtype=np.float64),
        cov_pos=np.broadcast_to(np.eye(3) * 100.0, (1, 3, 3)).copy(),
        t_update=np.array([2.0], dtype=np.float64),
        t_authorized=np.array([2.0], dtype=np.float64),
        confirmed=np.array([True]),
        is_decoy=np.array([True]),
        est_rcs_m2=np.array([0.25]),
        esm_bearings=(
            EsmBearing(
                t=2.0,
                receiver_slot=0,
                bearing_rad=math.pi,
                elevation_rad=0.0,
                sigma_rad=0.05,
                signal_strength=1.0,
            ),
        ),
    )
    advised = advisor.step(pic, sc.blue, None, t=2.0)
    assert advised
    assert all(5.0 <= o.cognitive_delay_s <= 15.0 for o in advised)

    # 2. Delayed CommandByNegation: blocked before delay & under comms outage
    eng = Engine(compiled)
    eng.reset(42)
    eng.queue_negation_order(
        NegationOrder(
            issue_t=1.0,
            cognitive_delay_s=5.0,
            order_type=NegationOrderType.SET_WCS,
            params={"wcs_interceptor": "WEAPONS_TIGHT", "layer": "interceptor"},
        )
    )
    # Step to t = 5.0 s (< 1.0 + 5.0 = 6.0 s): must not execute yet
    for _ in range(250):
        eng.step()
    assert eng.ctx.blue_command_state.wcs_interceptor_override is None
    assert not any(e["type"] == EventType.COMMAND_NEGATION.value for e in eng.events.to_list())

    # Cut comms on Blue sites past t = 6.0 s -> delivery remains blocked while comms_linked == False
    blue_slots = list(compiled.blue_site_slots)
    for _ in range(75):  # up to t = 6.5 s
        eng.state.comms_linked[blue_slots] = False
        eng.step()
    assert eng.ctx.blue_command_state.wcs_interceptor_override is None
    assert not any(e["type"] == EventType.COMMAND_NEGATION.value for e in eng.events.to_list())

    # Restore comms and step once -> order delivers with COMMAND_NEGATION event
    eng.state.comms_linked[blue_slots] = True
    eng.step()
    assert eng.ctx.blue_command_state.wcs_interceptor_override == WcsMode.WEAPONS_TIGHT
    neg_events = [e for e in eng.events.to_list() if e["type"] == EventType.COMMAND_NEGATION.value]
    assert len(neg_events) == 1
    assert neg_events[0]["t"] >= 6.0

    # 3. optimize_blue_defense_order improves/maintains Blue loss score & preserves dal_weight
    sc_m1 = Scenario.from_yaml(_REPO_ROOT / "scenarios" / "m1" / "m1_layered_defense.yaml")
    orig_dal_weights = [float(s.dal_weight) for s in sc_m1.blue.sites]
    opt_res = optimize_blue_defense_order(sc_m1, n_trials=4, seed=42)
    assert opt_res.n_trials == 4
    assert opt_res.best_score <= opt_res.baseline_score + 1e-12
    assert [float(s.dal_weight) for s in opt_res.best_blue_order.sites] == orig_dal_weights
    assert "Comparative evidence" in opt_res.scientific_framing
    assert len(opt_res.model_validity_envelope) >= 5
    assert MAX_SLOTS == 64
