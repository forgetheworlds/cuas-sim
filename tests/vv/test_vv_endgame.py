"""Analytic Swept-Segment CPA & Hopkinson-Cranz V&V benchmarks (SPEC §5.5, §8.1.5).

Verifies:
1. Two 100 m/s head-on bodies crossing mid-tick at 50 Hz (dt=0.02 s): swept_segment_cpa
   and step_endgame catch the impact while naive endpoint checks miss (tunneling prevented).
2. Lateral offset > r_a + r_b cleanly misses in both swept_segment_cpa and step_endgame.
3. prox_frag_pk returns 0.0 when d_CPA > r_fuze (and when out of fuze cone).
4. Hopkinson-Cranz P_k is strictly decreasing in R, strictly increasing in W, and
   invariant at equal scaled distance Z = R / W^(1/3).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    InterceptorConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SiteConfig,
)
from cuas_sim.core.events import EventLog, EventType
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.state import PlatformType, Role, Team, WorldState
from cuas_sim.systems.endgame import (
    hopkinson_cranz_pk,
    prox_frag_pk,
    step_endgame,
    swept_segment_cpa,
)


def _make_htk_ctx(
    *,
    y_offset: float = 0.0,
    r_int: float = 0.15,
    r_red: float = 0.40,
) -> tuple[SimpleNamespace, int, int]:
    dt = 0.02
    scenario = Scenario(
        name="vv_endgame_htk",
        blue=BlueDefenseOrder(
            sites=[SiteConfig(name="l1", pos_xy_m=(-500.0, 0.0), role="LAUNCHER_SITE")],
            interceptor=InterceptorConfig(
                warhead_mode="HIT_TO_KILL",
                fuze_radius_m=0.0,
                bounding_radius_m=r_int,
            ),
        ),
        red=RedStrikePlan(
            groups=[
                RedGroup(
                    name="g1",
                    count=1,
                    start_xy_m=(1.0, 0.0),
                    waypoints_xy_m=[(0.0, 0.0)],
                )
            ]
        ),
    )
    state = WorldState.create()
    state.reset()
    islot = state.allocate(
        team=Team.BLUE,
        platform_type=PlatformType.AIR_INTERCEPTOR,
        role=Role.INTERCEPTOR,
        pos=(1.0, 0.0, 200.0),
        vel=(100.0, 0.0, 0.0),
        bounding_radius_m=r_int,
    )
    state.prev_pos[islot] = np.array([-1.0, 0.0, 200.0], dtype=np.float64)

    rslot = state.allocate(
        team=Team.RED,
        platform_type=PlatformType.AIR_FIXED_WING,
        role=Role.STRIKE,
        pos=(-1.0, y_offset, 200.0),
        vel=(-100.0, 0.0, 0.0),
        bounding_radius_m=r_red,
    )
    state.prev_pos[rslot] = np.array([1.0, y_offset, 200.0], dtype=np.float64)

    ctx = SimpleNamespace(
        state=state,
        compiled=SimpleNamespace(scenario=scenario),
        rng=RngStreams(1),
        events=EventLog(record_verbose=True),
        t=dt,
        tick=1,
    )
    return ctx, islot, rslot


@pytest.mark.vv
def test_vv_swept_cpa_zero_tunneling_and_lateral_miss() -> None:
    """Two 100 m/s head-on bodies crossing mid-tick at 50 Hz hit via swept CPA, miss if offset."""
    dt = 0.02
    r_a = 0.15
    r_b = 0.40
    r_sum = r_a + r_b

    # Step at 100 m/s from +/-1.0 m to -/+1.0 m: both endpoint distances = 2.0 m > 0.55 m
    a0 = np.array([-1.0, 0.0, 200.0])
    a1 = np.array([1.0, 0.0, 200.0])
    b0 = np.array([1.0, 0.0, 200.0])
    b1 = np.array([-1.0, 0.0, 200.0])

    assert float(np.linalg.norm(a0 - b0)) == pytest.approx(2.0)
    assert float(np.linalg.norm(a1 - b1)) == pytest.approx(2.0)
    assert r_sum < 2.0  # Naive endpoint check misses (tunnels)

    d_cpa, s_star, rel_speed = swept_segment_cpa(a0, a1, b0, b1, dt=dt)
    assert d_cpa == pytest.approx(0.0, abs=1e-12)
    assert s_star == pytest.approx(0.5, abs=1e-12)
    assert rel_speed == pytest.approx(200.0, abs=1e-9)

    # Full step_endgame catches the mid-tick crossing
    ctx_hit, islot, rslot = _make_htk_ctx(y_offset=0.0, r_int=r_a, r_red=r_b)
    step_endgame(ctx_hit)
    assert not ctx_hit.state.alive[islot]
    assert not ctx_hit.state.alive[rslot]
    assert any(ev["type"] == EventType.DIRECT_IMPACT for ev in ctx_hit.events.to_list())

    # Lateral offset > r_a + r_b cleanly misses
    y_miss = r_sum + 0.10
    d_miss, s_miss, _ = swept_segment_cpa(
        a0, a1, b0 + [0.0, y_miss, 0.0], b1 + [0.0, y_miss, 0.0], dt=dt
    )
    assert d_miss == pytest.approx(y_miss, abs=1e-12)
    assert s_miss == pytest.approx(0.5, abs=1e-12)

    ctx_miss, islot_m, rslot_m = _make_htk_ctx(y_offset=y_miss, r_int=r_a, r_red=r_b)
    step_endgame(ctx_miss)
    assert ctx_miss.state.alive[islot_m]
    assert ctx_miss.state.alive[rslot_m]
    assert len(ctx_miss.events) == 0


@pytest.mark.vv
def test_vv_prox_frag_fuze_bounds() -> None:
    """prox_frag_pk returns 0.0 outside r_fuze or outside cone, and decays monotonically inside."""
    r_fuze = 3.0
    assert prox_frag_pk(d_cpa=3.01, rel_speed=150.0, r_fuze=r_fuze, in_cone=True) == 0.0
    assert prox_frag_pk(d_cpa=1.0, rel_speed=150.0, r_fuze=r_fuze, in_cone=False) == 0.0

    p_core = prox_frag_pk(d_cpa=0.5, rel_speed=150.0, r_fuze=r_fuze, in_cone=True)
    p_mid = prox_frag_pk(d_cpa=1.5, rel_speed=150.0, r_fuze=r_fuze, in_cone=True)
    p_edge = prox_frag_pk(d_cpa=2.8, rel_speed=150.0, r_fuze=r_fuze, in_cone=True)
    assert 1.0 >= p_core > p_mid > p_edge > 0.0


@pytest.mark.vv
def test_vv_hopkinson_cranz_scaling_laws() -> None:
    """Hopkinson-Cranz P_k: strictly decreasing in R, increasing in W, invariant at equal Z."""
    # Strictly decreasing in R at fixed W
    radii = [2.0, 5.0, 10.0, 20.0, 40.0]
    p_by_r = [hopkinson_cranz_pk(r, 10.0, "soft_radar_truck") for r in radii]
    assert all(p_by_r[i] > p_by_r[i + 1] for i in range(len(p_by_r) - 1))

    # Strictly increasing in W at fixed R
    masses = [1.0, 2.0, 8.0, 15.0, 50.0]
    p_by_w = [hopkinson_cranz_pk(10.0, w, "soft_radar_truck") for w in masses]
    assert all(p_by_w[i] < p_by_w[i + 1] for i in range(len(p_by_w) - 1))

    # Identical P_k at equal scaled distance Z = R / W^(1/3)
    # Z = 4.0 across (R=4, W=1), (R=8, W=8), (R=12, W=27), (R=16, W=64)
    for vuln in ("soft_radar_truck", "medium_vehicle", "hardened_command_bunker"):
        p_ref = hopkinson_cranz_pk(4.0, 1.0, vuln)
        for k in (2.0, 3.0, 4.0):
            p_scaled = hopkinson_cranz_pk(4.0 * k, k**3, vuln)
            assert p_scaled == pytest.approx(p_ref, rel=1e-12, abs=1e-12)

    # Hardened bunker has lower P_k than soft radar truck at equal (R, W)
    assert hopkinson_cranz_pk(5.0, 10.0, "hardened_command_bunker") < hopkinson_cranz_pk(
        5.0, 10.0, "soft_radar_truck"
    )


@pytest.mark.vv
def test_vv_prox_frag_rear_target_does_not_shadow_front_target() -> None:
    """Out-of-cone trailing target at smaller s* must not shadow a forward-cone PROX_FRAG hit."""
    dt = 0.02
    scenario = Scenario(
        name="vv_endgame_prox_cone",
        blue=BlueDefenseOrder(
            sites=[SiteConfig(name="l1", pos_xy_m=(-500.0, 0.0), role="LAUNCHER_SITE")],
            interceptor=InterceptorConfig(
                warhead_mode="PROX_FRAG",
                fuze_radius_m=3.0,
                bounding_radius_m=0.15,
            ),
        ),
        red=RedStrikePlan(
            groups=[
                RedGroup(
                    name="g1",
                    count=1,
                    start_xy_m=(10.0, 0.0),
                    waypoints_xy_m=[(0.0, 0.0)],
                )
            ]
        ),
    )

    state = WorldState.create()
    state.reset()
    islot = state.allocate(
        team=Team.BLUE,
        platform_type=PlatformType.AIR_INTERCEPTOR,
        role=Role.INTERCEPTOR,
        pos=(6.0, 0.0, 500.0),
        vel=(300.0, 0.0, 0.0),
        bounding_radius_m=0.15,
    )
    state.prev_pos[islot] = np.array([0.0, 0.0, 500.0], dtype=np.float64)

    r_rear = state.allocate(
        team=Team.RED,
        platform_type=PlatformType.AIR_FIXED_WING,
        role=Role.STRIKE,
        pos=(-2.0, 0.0, 500.0),
        vel=(0.0, 0.0, 0.0),
        bounding_radius_m=0.40,
    )
    state.prev_pos[r_rear] = np.array([-2.0, 0.0, 500.0], dtype=np.float64)

    r_front = state.allocate(
        team=Team.RED,
        platform_type=PlatformType.AIR_FIXED_WING,
        role=Role.STRIKE,
        pos=(4.0, 1.0, 500.0),
        vel=(0.0, 0.0, 0.0),
        bounding_radius_m=0.40,
    )
    state.prev_pos[r_front] = np.array([4.0, 1.0, 500.0], dtype=np.float64)

    ctx = SimpleNamespace(
        state=state,
        compiled=SimpleNamespace(scenario=scenario),
        rng=RngStreams(0),
        events=EventLog(record_verbose=True),
        t=dt,
        tick=1,
    )
    step_endgame(ctx)

    prox_events = [ev for ev in ctx.events.to_list() if ev["type"] == EventType.PROX_DETONATE]
    assert len(prox_events) == 1
    assert prox_events[0]["slot"] == islot
    assert prox_events[0]["other"] == r_front
    assert prox_events[0]["d_cpa"] == pytest.approx(1.0, abs=1e-12)
    assert prox_events[0]["s_star"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert not state.alive[islot]
    assert state.alive[r_rear]
    assert not state.alive[r_front]
