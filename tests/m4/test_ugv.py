"""M4 UGV tests: terrain clamp, normal-aligned attitude, bicycle / diff-drive kinematics, slope-scaled speed,
impassable masking, and 2D A* routing around a cliff."""

from __future__ import annotations

import numpy as np
import pytest

from cuas_sim.command.schemas import ScenarioConfig
from cuas_sim.core.coords import rpy_to_matrix
from cuas_sim.core.engine import SimEngine
from cuas_sim.core.enums import PlatformType
from cuas_sim.core.state import WorldState
from cuas_sim.platforms.intent import Intent
from cuas_sim.platforms.ugv import UgvTrackedModel, UgvWheeledModel, normal_aligned_rp
from cuas_sim.terrain.provider import GridTerrain
from cuas_sim.terrain.traversability import astar, cost_grid, world_to_cell

RES = 20.0


def cliff_terrain() -> GridTerrain:
    """Flat 2 km x 1.2 km plain with a 60 m vertical cliff wall at x=1000 m spanning y in [0, 800] m (gap at
    the
    north end y > 900 m)."""
    nx, ny = 101, 61
    z = np.full((nx, ny), 500.0)
    ix = int(1000 / RES)
    z[ix : ix + 2, : int(800 / RES)] = 560.0  # 2-cell-thick wall, slope ~ atan(60/20) >> climb limit
    return GridTerrain(z, RES)


def slope_terrain(slope_deg: float) -> GridTerrain:
    nx, ny = 101, 41
    x = np.arange(nx) * RES
    z = 500.0 + np.tan(np.deg2rad(slope_deg)) * x[:, None] * np.ones((1, ny))
    return GridTerrain(z, RES)


def _state_with(n_ugv: int, ptype: PlatformType, xy, yaw=0.0, terrain=None, h=0.6):
    st = WorldState()
    idx = []
    for k in range(n_ugv):
        i = st.allocate_slot()
        st.alive[i] = True
        st.platform_type[i] = ptype
        st.pos[i] = (xy[0], xy[1] + 30 * k, float(terrain.elevation(*xy)) + h)
        st.rpy[i, 2] = yaw
        idx.append(i)
    return st, np.array(idx)


def _drive(model, st, idx, terrain, policy_fn, seconds, dt=0.02, cells=None):
    cost = model.cost(terrain)
    for _ in range(int(seconds / dt)):
        intents = [policy_fn(st.pos[i]) for i in idx]
        model.step(st, idx, intents, terrain, None, dt, [])
        st.t += dt
        if cells is not None:
            for i in idx:
                cells.append(np.isfinite(cost[world_to_cell(terrain, *st.pos[i, :2])]))
    return st


def test_normal_aligned_attitude_matches_surface_normal():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.normal(size=3)
        n[2] = abs(n[2]) + 1.0
        n /= np.linalg.norm(n)
        yaw = rng.uniform(-np.pi, np.pi)
        r, p = normal_aligned_rp(n, yaw)
        R = rpy_to_matrix(r, p, yaw)
        assert np.allclose(R[:, 2], n, atol=1e-9)  # body +Z = surface normal
        fwd_h = R[:, 0][:2] / np.linalg.norm(R[:, 0][:2])
        assert np.allclose(fwd_h, [np.cos(yaw), np.sin(yaw)], atol=1e-9)  # nose keeps the heading


@pytest.mark.parametrize(
    "model_cls,ptype", [(UgvWheeledModel, PlatformType.UGV_W), (UgvTrackedModel, PlatformType.UGV_T)]
)
def test_terrain_clamp_and_uphill_pitch(model_cls, ptype):
    terr = slope_terrain(10.0)
    m = model_cls()
    st, idx = _state_with(1, ptype, (200.0, 400.0), 0.0, terr, m.p.h_chassis)
    _drive(m, st, idx, terr, lambda p: Intent(0.0, 0.0, 1, 20.0), 20.0)
    i = idx[0]
    assert st.pos[i, 2] == pytest.approx(terr.elevation(*st.pos[i, :2]) + m.p.h_chassis, abs=1e-9)
    assert st.rpy[i, 1] == pytest.approx(np.deg2rad(10.0), abs=np.deg2rad(0.5))  # nose up driving East uphill
    assert abs(st.rpy[i, 0]) < 1e-6


@pytest.mark.parametrize(
    "model_cls,ptype", [(UgvWheeledModel, PlatformType.UGV_W), (UgvTrackedModel, PlatformType.UGV_T)]
)
def test_slope_scales_speed(model_cls, ptype):
    speeds = []
    for sl in (0.0, 15.0):
        terr = slope_terrain(sl)
        m = model_cls()
        st, idx = _state_with(1, ptype, (100.0, 400.0), 0.0, terr, m.p.h_chassis)
        _drive(m, st, idx, terr, lambda p: Intent(0.0, 0.0, 1, 50.0), 15.0)
        speeds.append(float(st.speed[idx[0]]))
        cost = float(m.cost(terr)[world_to_cell(terr, *st.pos[idx[0], :2])])
        assert speeds[-1] == pytest.approx(m.p.v_max / cost, rel=0.03)
    assert speeds[1] < speeds[0]


def test_bicycle_turn_radius():
    terr = slope_terrain(0.0)
    m = UgvWheeledModel()
    st, idx = _state_with(1, PlatformType.UGV_W, (1000.0, 400.0), 0.0, terr)
    yaws = []
    for _ in range(int(8 / 0.02)):
        m.step(
            st, idx, [Intent(st.rpy[idx[0], 2] + 1.5, 0.0, 1, 5.0)], terr, None, 0.02, []
        )  # saturated left steer
        yaws.append(st.rpy[idx[0], 2])
    r_expected = m.p.wheelbase / np.tan(m.p.delta_max)
    yaw_rate = float(st.speed[idx[0]]) / r_expected
    # once steering + speed lags settle, psi_dot = v/L tan(delta_max)
    d = np.unwrap(yaws)
    meas = (d[-1] - d[-51]) / (50 * 0.02)
    assert meas == pytest.approx(yaw_rate, rel=0.05)


def test_tracked_pivots_in_place_and_track_speed_limit():
    terr = slope_terrain(0.0)
    m = UgvTrackedModel()
    st, idx = _state_with(1, PlatformType.UGV_T, (1000.0, 400.0), 0.0, terr, m.p.h_chassis)
    p0 = st.pos[idx[0]].copy()
    _drive(m, st, idx, terr, lambda p: Intent(np.pi, 0.0, 1, 0.0), 3.0)  # zero speed, 180 deg heading change
    assert np.linalg.norm(st.pos[idx[0], :2] - p0[:2]) < 1e-9
    assert abs(st.rpy[idx[0], 2]) > 2.0  # rotated in place (diff drive)
    v = m._limit_speed(m.p.v_max, m.p.omega_max)
    assert v + m.p.omega_max * m.p.track_width / 2 <= m.p.v_max + 1e-9


def test_cost_grid_masks_cliff():
    terr = cliff_terrain()
    for kind in ("wheeled", "tracked"):
        c = cost_grid(terr, kind)
        assert not np.isfinite(c[int(1000 / RES), 10])
        assert np.isfinite(c[10, 10]) and c[10, 10] == pytest.approx(1.0)


def test_astar_routes_around_cliff():
    terr = cliff_terrain()
    cost = cost_grid(terr, "wheeled")
    s, g = world_to_cell(terr, 600.0, 300.0), world_to_cell(terr, 1400.0, 300.0)
    path = astar(cost, s, g)
    assert path and path[0] == s and path[-1] == g
    assert all(np.isfinite(cost[c]) for c in path)
    assert max(c[1] for c in path) * RES > 800.0  # detours through the northern gap
    for a, b in zip(path[:-1], path[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1  # 8-connected
    # straight line would cross the wall
    assert any(not np.isfinite(cost[int(1000 / RES) + k, 15]) for k in range(2))


@pytest.mark.parametrize(
    "model_cls,ptype,kind",
    [(UgvWheeledModel, PlatformType.UGV_W, "wheeled"), (UgvTrackedModel, PlatformType.UGV_T, "tracked")],
)
def test_ugv_never_enters_impassable_cell(model_cls, ptype, kind):
    terr = cliff_terrain()
    m = model_cls()
    # (a) naive straight-at-goal driving into the wall: it is stopped at the wall, never inside it
    st, idx = _state_with(3, ptype, (600.0, 200.0), 0.0, terr, m.p.h_chassis)
    cells: list[bool] = []
    goal = np.array([1400.0, 300.0])
    _drive(
        m,
        st,
        idx,
        terr,
        lambda p: Intent(float(np.arctan2(*(goal - p[:2])[::-1])), 0.0, 1, 14.0),
        60.0,
        cells=cells,
    )
    assert all(cells)
    assert np.all(st.pos[idx, 0] < 1000.0)  # held on the west side
    # (b) A*-routed: reaches the goal side through the gap, still never in an inf cell
    from cuas_sim.policies.baselines.ugv_route import UgvRoutePolicy

    st, idx = _state_with(1, ptype, (600.0, 300.0), 0.0, terr, m.p.h_chassis)
    pol = UgvRoutePolicy(goal, start_xy=(600.0, 300.0), speed=10.0, kind=kind)
    pol.plan(terr)
    cells = []
    _drive(m, st, idx, terr, lambda p: pol.act(p, None), 240.0, cells=cells)
    assert all(cells)
    assert np.linalg.norm(st.pos[idx[0], :2] - goal) < 60.0


def test_engine_spawns_and_drives_ugv():
    terr = {
        "size_x_m": 3000,
        "size_y_m": 2000,
        "res_m": 40,
        "ridge_x_m": 1500,
        "ridge_height_m": 300,
        "ridge_width_m": 300,
        "valley_width_m": 250,
        "roughness_m": 5.0,
        "flank_slope": 0.08,
    }
    cfg = ScenarioConfig.model_validate(
        {
            "name": "ugv",
            "duration_s": 60.0,
            "master_seed": 3,
            "terrain": terr,
            "early_stop": False,
            "red": {
                "platforms": [
                    {
                        "name": "u1",
                        "platform": "GROUND_WHEELED",
                        "x": 300,
                        "y": 1000,
                        "z": 0,
                        "role": "isr",
                        "speed_mps": 10,
                        "policy": "ugv_route",
                        "policy_params": {"target_xy": [2700, 1000], "kind": "wheeled"},
                    },
                    {
                        "name": "u2",
                        "platform": "GROUND_TRACKED",
                        "x": 300,
                        "y": 900,
                        "z": 0,
                        "role": "isr",
                        "speed_mps": 7,
                        "policy": "ugv_route",
                        "policy_params": {"target_xy": [2700, 950], "kind": "tracked"},
                    },
                ]
            },
        }
    )
    eng = SimEngine(cfg)
    st = eng.state
    ids = [i for i in range(64) if st.platform_type[i] in (PlatformType.UGV_W, PlatformType.UGV_T)]
    assert len(ids) == 2
    x0 = st.pos[ids, 0].copy()
    for _ in range(int(60 / 0.02)):
        eng.step()
        for i in ids:
            assert st.pos[i, 2] == pytest.approx(
                eng.terrain.elevation(*st.pos[i, :2])
                + (0.6 if st.platform_type[i] == PlatformType.UGV_W else 0.8)
            )
    assert np.all(st.pos[ids, 0] - x0 > 250.0)  # made progress through the valley
