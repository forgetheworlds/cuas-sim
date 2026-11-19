"""P0 frozen architectural, coordinate, RNG, state, and Engine contract tests."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from cuas_sim.command.picture import EffectorView, TacticalPicture
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    LauncherConfig,
    RadarConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SiteConfig,
    WcsMode,
)
from cuas_sim.core.coords import (
    B_ENU_TO_THREE,
    G0,
    enu_to_three,
    heading_unit,
    matrix_enu_to_three,
    quat_xyzw_to_matrix,
    rpy_to_matrix,
    rpy_to_quat_xyzw,
    wrap_pi,
)
from cuas_sim.core.engine import STAGES, Engine, EpisodeContext
from cuas_sim.core.events import EventLog, EventType
from cuas_sim.core.registries import (
    get_payload,
    get_platform,
    get_policy,
    register_payload,
    register_platform,
    register_policy,
)
from cuas_sim.core.rng import SUBSYSTEMS, RngStreams
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import MAX_SLOTS, PlatformType, Role, Team, WorldState
from cuas_sim.systems.guidance import can_engage


def _make_sample_scenario() -> Scenario:
    return Scenario(
        name="p0_smoke",
        blue=BlueDefenseOrder(
            sites=[
                SiteConfig(
                    name="radar_1",
                    pos_xy_m=(0.0, 0.0),
                    role="RADAR_SITE",
                    dal_weight=0.5,
                    radar=RadarConfig(),
                ),
                SiteConfig(
                    name="launcher_1",
                    pos_xy_m=(50.0, 0.0),
                    role="LAUNCHER_SITE",
                    dal_weight=0.5,
                    launcher=LauncherConfig(ammo=2),
                ),
            ]
        ),
        red=RedStrikePlan(
            groups=[
                RedGroup(
                    name="strike_alpha",
                    count=2,
                    start_xy_m=(-3000.0, 0.0),
                    waypoints_xy_m=[(0.0, 0.0)],
                )
            ]
        ),
    )


@pytest.mark.contract
def test_engine_runs_4250_noop_ticks_and_double_buffers_picture() -> None:
    compiled = compile_scenario(_make_sample_scenario())

    # Pure no-op Engine run over 4,250 ticks (85.0 s at 50 Hz)
    noop_engine = Engine(compiled)
    assert tuple(s.name for s in noop_engine.stages) == STAGES
    noop_res = noop_engine.run_episode(master_seed=42)
    assert noop_res.ticks == 4250
    assert noop_res.t_end == pytest.approx(85.0)

    order_log: list[str] = []
    seen_published_times: list[float] = []

    class _TrackerSpy:
        name = "tracker"

        def reset(self, ctx: EpisodeContext) -> None:
            return None

        def step(self, ctx: EpisodeContext) -> None:
            if ctx.tick == 0:
                order_log.append(self.name)
            ctx.picture_pending = TacticalPicture(
                t_published=ctx.t,
                track_id=np.array([1], dtype=np.int32),
                pos=np.array([[10.0, 20.0, 30.0]], dtype=np.float64),
                vel=np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
                cov_pos=np.eye(3, dtype=np.float64)[None, :, :],
                t_update=np.array([ctx.t], dtype=np.float64),
                t_authorized=np.array([ctx.t], dtype=np.float64),
                confirmed=np.array([True], dtype=np.bool_),
            )

    class _PolicySpy:
        name = "policies"

        def reset(self, ctx: EpisodeContext) -> None:
            return None

        def step(self, ctx: EpisodeContext) -> None:
            if ctx.tick == 0:
                order_log.append(self.name)
            if len(seen_published_times) < 5:
                seen_published_times.append(ctx.picture_visible.t_published)

    class _OrderSpy:
        def __init__(self, name: str) -> None:
            self.name = name

        def reset(self, ctx: EpisodeContext) -> None:
            return None

        def step(self, ctx: EpisodeContext) -> None:
            if ctx.tick == 0:
                order_log.append(self.name)

    stages = {
        "sensors": _OrderSpy("sensors"),
        "comms_ew": _OrderSpy("comms_ew"),
        "tracker": _TrackerSpy(),
        "command": _OrderSpy("command"),
        "policies": _PolicySpy(),
        "platforms": _OrderSpy("platforms"),
        "endgame": _OrderSpy("endgame"),
        "telemetry": _OrderSpy("telemetry"),
    }

    engine = Engine(compiled, stages=stages)
    result = engine.run_episode(master_seed=123)

    assert result.ticks == 4250
    assert result.t_end == pytest.approx(85.0)
    assert order_log == list(STAGES)
    # Tick 0 sees initial empty picture (t_published=0.0); tick 1 sees tick 0's published picture
    assert seen_published_times[:3] == [0.0, 0.0, 0.02]


@pytest.mark.contract
def test_reset_determinism_and_rng_stream_isolation() -> None:
    compiled = compile_scenario(_make_sample_scenario())
    engine = Engine(compiled)

    engine.reset(master_seed=99)
    pos_a = engine.state.pos.copy()
    radar_a = engine.rng.radar.random(5)
    endgame_a = engine.rng.endgame.random(5)

    # Perturb radar stream extra times; endgame on a fresh reset with same seed must match
    _ = engine.rng.radar.random(100)
    engine.reset(master_seed=99)
    pos_b = engine.state.pos.copy()
    radar_b = engine.rng.radar.random(5)
    endgame_b = engine.rng.endgame.random(5)

    assert np.array_equal(pos_a, pos_b)
    assert np.array_equal(radar_a, radar_b)
    assert np.array_equal(endgame_a, endgame_b)

    # Different seed yields distinct draws
    engine.reset(master_seed=100)
    assert not np.array_equal(radar_a, engine.rng.radar.random(5))
    assert len(SUBSYSTEMS) == 10
    streams = RngStreams(7)
    for name in SUBSYSTEMS:
        assert hasattr(streams, name)


@pytest.mark.contract
def test_coords_so3_basis_and_rpy_roundtrip() -> None:
    assert abs(G0 - 9.80665) < 1e-12
    assert np.linalg.det(B_ENU_TO_THREE) == pytest.approx(1.0)
    assert np.allclose(B_ENU_TO_THREE @ B_ENU_TO_THREE.T, np.eye(3))

    assert wrap_pi(np.pi) == pytest.approx(np.pi)
    assert wrap_pi(-np.pi) == pytest.approx(np.pi)
    assert wrap_pi(3.0 * np.pi) == pytest.approx(np.pi)
    assert wrap_pi(-0.5 * np.pi) == pytest.approx(-0.5 * np.pi)

    assert np.allclose(heading_unit(0.0), [1.0, 0.0, 0.0])
    assert np.allclose(heading_unit(0.5 * np.pi), [0.0, 1.0, 0.0])

    # Single (3,) and batched (N, 3) RPY -> Matrix & Quaternion round-trip
    rpy_single = np.array([0.25, -0.35, 1.1], dtype=np.float64)
    r_single = rpy_to_matrix(rpy_single)
    q_single = rpy_to_quat_xyzw(rpy_single)
    assert np.linalg.det(r_single) == pytest.approx(1.0)
    assert np.allclose(r_single.T @ r_single, np.eye(3), atol=1e-12)
    assert np.allclose(quat_xyzw_to_matrix(q_single), r_single, atol=1e-12)

    # Cross-check against scipy Rotation: Rz(psi) * Ry(-theta) * Rx(phi)
    r_scipy = (
        Rotation.from_euler("z", rpy_single[2])
        * Rotation.from_euler("y", -rpy_single[1])
        * Rotation.from_euler("x", rpy_single[0])
    ).as_matrix()
    assert np.allclose(r_single, r_scipy, atol=1e-12)

    # Nose-up pitch (+theta) points +X_body toward +Z_ENU (Up)
    r_pitch_up = rpy_to_matrix(np.array([0.0, 0.5, 0.0]))
    fwd_enu = r_pitch_up @ np.array([1.0, 0.0, 0.0])
    assert fwd_enu[2] > 0.0

    rpy_batch = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.2, -0.4],
            [-0.6, 0.3, 2.5],
        ],
        dtype=np.float64,
    )
    r_batch = rpy_to_matrix(rpy_batch)
    q_batch = rpy_to_quat_xyzw(rpy_batch)
    assert r_batch.shape == (3, 3, 3)
    assert q_batch.shape == (3, 4)
    assert np.allclose(quat_xyzw_to_matrix(q_batch), r_batch, atol=1e-12)

    p_enu = np.array([10.0, 20.0, 30.0])
    assert np.allclose(enu_to_three(p_enu), [10.0, 30.0, -20.0])
    r_three = matrix_enu_to_three(r_single)
    assert np.linalg.det(r_three) == pytest.approx(1.0)


@pytest.mark.contract
def test_world_state_reset_and_slot_allocation() -> None:
    state = WorldState.create()
    assert state.pos.shape == (MAX_SLOTS, 3)
    assert len(state.name) == MAX_SLOTS

    for i in range(MAX_SLOTS):
        slot = state.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_FIXED_WING,
            role=Role.STRIKE,
            name=f"uav_{i}",
            pos=(float(i), 1.0, 100.0),
        )
        assert slot == i

    with pytest.raises(RuntimeError):
        state.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_FIXED_WING,
        )

    state.reset()
    assert state.t == 0.0
    assert state.step_idx == 0
    assert not np.any(state.allocated)
    assert not np.any(state.alive)
    assert not np.any(state.active)
    assert np.all(state.pos == 0.0)
    assert np.all(state.prev_pos == 0.0)
    assert np.all(state.owner_slot == -1)
    assert all(n == "" for n in state.name)


@pytest.mark.contract
def test_scenario_yaml_validation_sha256_and_pickle(tmp_path: Path) -> None:
    yaml_text = """
name: test_yaml
blue:
  sites:
    - name: radar_a
      pos_xy_m: [0.0, 0.0]
      role: RADAR_SITE
      dal_weight: 1.0
red:
  groups:
    - name: group_a
      count: 2
      start_xy_m: [-2000.0, 100.0]
      waypoints_xy_m: [[0.0, 0.0]]
"""
    p = tmp_path / "scenario.yaml"
    p.write_text(yaml_text, encoding="utf-8")

    s1 = Scenario.from_yaml(p)
    s2 = Scenario.from_yaml(p)
    assert s1.sha256() == s2.sha256()

    compiled = compile_scenario(s1)
    roundtrip = pickle.loads(pickle.dumps(compiled))
    assert roundtrip.scenario_hash == compiled.scenario_hash
    assert len(roundtrip.entities) == len(compiled.entities)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml_text + "\nunexpected_extra: 123\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Scenario.from_yaml(bad_yaml)


@pytest.mark.contract
def test_registries_events_and_guidance_gate() -> None:
    @register_platform("test_p0_plat")
    class _Plat:
        pass

    @register_payload("test_p0_pay")
    class _Pay:
        pass

    @register_policy("test_p0_pol")
    class _Pol:
        pass

    assert get_platform("test_p0_plat") is _Plat
    assert get_payload("test_p0_pay") is _Pay
    assert get_policy("test_p0_pol") is _Pol

    with pytest.raises(ValueError):
        register_platform("test_p0_plat")(_Plat)
    with pytest.raises(ValueError):
        register_payload("test_p0_pay")(_Pay)
    with pytest.raises(ValueError):
        register_policy("test_p0_pol")(_Pol)

    assert len(EventType) == 15
    ev_quiet = EventLog(record_verbose=False)
    ev_quiet.emit(EventType.DETECT, t=0.1, tick=5, slot=0, other=1)
    ev_quiet.emit(EventType.CFIT, t=0.2, tick=10, slot=1)
    assert len(ev_quiet) == 1

    ev_loud = EventLog(record_verbose=True)
    ev_loud.emit(EventType.DETECT, t=0.1, tick=5, slot=0, other=1)
    ev_loud.emit(EventType.CFIT, t=0.2, tick=10, slot=1)
    assert len(ev_loud) == 2

    eff = EffectorView(
        slot=1,
        kind="LAUNCHER",
        pos=np.array([0.0, 0.0, 10.0]),
        ammo=2,
        cooldown_s=0.0,
        r_min_m=100.0,
        r_max_m=3000.0,
        alt_min_m=10.0,
        alt_max_m=2000.0,
    )
    order = BlueDefenseOrder(
        sites=[SiteConfig(name="l1", pos_xy_m=(0.0, 0.0), role="LAUNCHER_SITE")],
        wcs_interceptor=WcsMode.WEAPONS_FREE,
    )
    res_ok = can_engage(eff, {"pos": [1000.0, 0.0, 200.0], "track_id": 1}, order)
    assert res_ok.ok
    assert res_ok.reason == "ok"

    order_hold = order.model_copy(update={"wcs_interceptor": WcsMode.WEAPONS_HOLD})
    res_hold = can_engage(eff, {"pos": [1000.0, 0.0, 200.0], "track_id": 1}, order_hold)
    assert not res_hold.ok
    assert res_hold.reason == "wcs_hold"
