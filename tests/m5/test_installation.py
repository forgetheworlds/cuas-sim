"""M5 base realism: installation layout, LOS occlusion, blast/hardness, earthworks, fires, services,
determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cuas_sim.core.engine import SimEngine, load_scenario, run_episode
from cuas_sim.systems.installation import InstallationSystem
from cuas_sim.terrain.installation import HARDNESS, InstallationLayout, load_installation
from cuas_sim.terrain.provider import MountainParams, ParametricMountainTerrain
from cuas_sim.terrain.viewshed import ViewshedGrid

ROOT = Path(__file__).resolve().parents[2]
FOB = ROOT / "scenarios" / "fob_m5.yaml"

REQUIRED_KINDS = {
    "runway",
    "taxiway",
    "helipad",
    "aircraft_shelter",
    "hangar",
    "fuel_tank",
    "ammo_magazine",
    "toc",
    "comms_tower",
    "generator",
    "barracks",
    "maintenance",
    "vehicle_park",
    "water_tower",
    "bunker",
    "ecp",
    "atc_tower",
    "satcom",
    "medical",
    "warehouse",
    "fire_station",
}


@pytest.fixture(scope="module")
def layout() -> InstallationLayout:
    return load_installation("fob_valley")


def _flat_terrain():
    return ParametricMountainTerrain(
        MountainParams(
            size_x_m=2000, size_y_m=2000, res_m=20, ridge_height_m=0, flank_slope=0.0, roughness_m=0.0
        )
    )


def test_layout_has_realistic_inventory(layout):
    kinds = {s.kind for s in layout.structures}
    assert REQUIRED_KINDS <= kinds, REQUIRED_KINDS - kinds
    assert layout.n >= 50
    assert {w.kind for w in layout.walls} >= {"berm", "t_wall", "hesco"}
    assert len(layout.fences) >= 1 and len(layout.roads) >= 4
    for s in layout.structures:
        assert s.hardness in HARDNESS
        assert s.L > 0 and s.W > 0 and s.H > 0 and s.dal_weight >= 0 and s.unit_cost >= 0
    assert np.sum(layout.weight) > 0.5
    provides = {p for s in layout.structures for p in s.provides}
    assert {"power", "c2", "comms", "comms_backup", "fuel", "water", "firefighting"} <= provides


def test_asp_quantity_distance(layout):
    """Ammunition magazines are set apart (>= 400 m) from billeting, C2 and medical (inhabited buildings)."""
    mags = [s for s in layout.structures if s.kind == "ammo_magazine"]
    inhabited = [s for s in layout.structures if s.kind in ("barracks", "toc", "medical", "dfac")]
    d = min(np.hypot(m.cx - h.cx, m.cy - h.cy) for m in mags for h in inhabited)
    assert d >= 400.0


def test_box_distance_and_contact(layout):
    k = layout.index["hangar_1"]
    top = layout.z0[k] + layout.H[k]
    inside = np.array([[layout.cx[k], layout.cy[k], layout.z0[k] + 1.0]])
    above = np.array([[layout.cx[k], layout.cy[k], top + 10.0]])
    assert layout.box_distance(inside)[0, k] == 0.0
    assert layout.box_distance(above)[0, k] == pytest.approx(10.0)
    side = np.array([[layout.cx[k] + layout.hl[k] + 3.0, layout.cy[k], layout.z0[k] + 2.0]])
    assert layout.box_distance(side)[0, k] == pytest.approx(3.0)


def test_terrain_grading_flattens_airfield(layout):
    terr = ParametricMountainTerrain(
        MountainParams(
            size_x_m=8000,
            size_y_m=5000,
            res_m=50,
            ridge_x_m=4000,
            ridge_height_m=400,
            ridge_width_m=700,
            valley_width_m=450,
            flank_slope=0.05,
            roughness_m=20.0,
        )
    )
    raw = terr.z.copy()
    layout.grade_terrain(terr)
    xs, ys = terr.grid_coords()
    ix = (xs > 4900) & (xs < 6550)
    iy = (ys > 2000) & (ys < 2900)
    pad = terr.z[np.ix_(ix, iy)]
    # residual from a plane is ~0 and grade <= 1.5 %
    X, Y = np.meshgrid(xs[ix], ys[iy], indexing="ij")
    A = np.column_stack([np.ones(pad.size), X.ravel(), Y.ravel()])
    coef, res, *_ = np.linalg.lstsq(A, pad.ravel(), rcond=None)
    assert np.max(np.abs(A @ coef - pad.ravel())) < 1e-6
    assert abs(coef[1]) <= 0.0151 and abs(coef[2]) <= 0.0151
    assert np.std(raw[np.ix_(ix, iy)]) > np.std(pad)  # earthworks removed relief


def test_structures_occlude_viewshed():
    terr = _flat_terrain()
    lay = InstallationLayout(
        {
            "structures": [
                {
                    "name": "wall_bldg",
                    "kind": "hangar",
                    "cx": 1100,
                    "cy": 1000,
                    "L": 20,
                    "W": 60,
                    "yaw_deg": 0,
                    "H": 15,
                }
            ]
        }
    )
    lay.place_on(terr)
    plain = ViewshedGrid(terr, (1000, 1000), 5.0)
    occl = ViewshedGrid(terr, (1000, 1000), 5.0, occluders=lay)
    z0 = terr.elevation(1500, 1000)
    # 500 m behind a 15 m hangar 100 m away from a 5 m mast: masked below ~ z0 + 5 + 10*500/90
    assert plain.visible(1500, 1000, z0 + 20.0)
    assert not occl.visible(1500, 1000, z0 + 20.0)
    assert occl.visible(1500, 1000, z0 + 80.0)
    # unaffected off-axis and in front of the building
    assert occl.visible(1000, 1500, z0 + 20.0) and occl.visible(1050, 1000, z0 + 6.0)
    assert np.all(occl.grid >= plain.grid - 1e-9)


def test_hardness_ordering_and_wall_masking():
    terr = _flat_terrain()
    lay = InstallationLayout(
        {
            "structures": [
                {
                    "name": "tent",
                    "kind": "barracks",
                    "cx": 1000,
                    "cy": 1000,
                    "L": 10,
                    "W": 10,
                    "yaw_deg": 0,
                    "H": 4,
                },
                {
                    "name": "has",
                    "kind": "aircraft_shelter",
                    "cx": 1000,
                    "cy": 1040,
                    "L": 10,
                    "W": 10,
                    "yaw_deg": 0,
                    "H": 4,
                },
                {
                    "name": "toc",
                    "kind": "toc",
                    "cx": 1040,
                    "cy": 1000,
                    "L": 10,
                    "W": 10,
                    "yaw_deg": 0,
                    "H": 4,
                },
            ],
            "walls": [
                {"name": "tw", "kind": "t_wall", "pts": [[1033, 990], [1033, 1010]], "H": 3.7, "T": 0.6}
            ],
        }
    )
    lay.place_on(terr)
    z = terr.elevation(1000, 1000)
    rng = np.random.default_rng(0)
    # identical 8 kg burst 8 m from each box face
    sysA = InstallationSystem(lay)
    ev: list = []
    sysA.apply_blast(np.array([1000, 1013, z + 1]), 8.0, 0.0, None, ev, rng)  # 8 m from tent face / has face
    hits = {e["name"]: e["damage"] for e in ev if e["type"] == "STRUCTURE_HIT"}
    assert hits["tent"] > hits.get("has", 0.0)
    sysB = InstallationSystem(lay)
    ev2: list = []
    sysB.apply_blast(
        np.array([1031, 1000, z + 1]), 8.0, 0.0, None, ev2, rng
    )  # 4 m from toc face, wall between
    sysC = InstallationSystem(InstallationLayout({"structures": lay.data["structures"]}))
    sysC.L.place_on(terr)
    ev3: list = []
    sysC.apply_blast(np.array([1031, 1000, z + 1]), 8.0, 0.0, None, ev3, rng)
    d_wall = {e["name"]: e["damage"] for e in ev2 if e["type"] == "STRUCTURE_HIT"}.get("toc", 0.0)
    d_open = {e["name"]: e["damage"] for e in ev3 if e["type"] == "STRUCTURE_HIT"}.get("toc", 0.0)
    assert d_open > d_wall


def test_fire_spread_and_sympathetic_detonation(layout):
    terr = _flat_terrain()
    lay = InstallationLayout(
        {
            "structures": [
                {
                    "name": "t1",
                    "kind": "fuel_tank",
                    "cx": 1000,
                    "cy": 1000,
                    "L": 12,
                    "W": 12,
                    "yaw_deg": 0,
                    "H": 8,
                },
                {
                    "name": "t2",
                    "kind": "fuel_tank",
                    "cx": 1025,
                    "cy": 1000,
                    "L": 12,
                    "W": 12,
                    "yaw_deg": 0,
                    "H": 8,
                },
                {
                    "name": "m1",
                    "kind": "ammo_magazine",
                    "cx": 1300,
                    "cy": 1000,
                    "L": 24,
                    "W": 12,
                    "yaw_deg": 90,
                    "H": 5,
                    "net_explosive_kg": 2000,
                    "p_secondary": 1.0,
                },
                {
                    "name": "hut",
                    "kind": "barracks",
                    "cx": 1300,
                    "cy": 1060,
                    "L": 20,
                    "W": 10,
                    "yaw_deg": 0,
                    "H": 4,
                },
            ]
        }
    )
    lay.place_on(terr)
    s = InstallationSystem(lay)
    rng = np.random.default_rng(1)
    ev: list = []
    s._damage(np.array([0]), np.array([0.8]), 0.0, None, "warhead", ev, rng)
    assert any(e["type"] == "FIRE_START" and e["name"] == "t1" for e in ev)
    for i in range(int(260 / 0.02)):
        s.step(i * 0.02, 0.02, ev, rng)
    assert s.hp[1] < 1.0  # radiant heat on the adjacent tank
    assert any(e["type"] == "FIRE_OUT" for e in ev)
    s._damage(np.array([2]), np.array([0.6]), 300.0, None, "warhead", ev, rng)
    s.step(300.0, 0.02, ev, rng)
    assert any(e["type"] == "SECONDARY_DETONATION" for e in ev)
    assert s.hp[3] < 0.6  # 2 t NEW at ~50 m wrecks a soft hut


def test_service_dependencies():
    lay = load_installation("fob_valley")
    lay.place_on(_flat_terrain())
    s = InstallationSystem(lay)
    ev: list = []
    rng = np.random.default_rng(0)
    for name in ("gen_plant_a", "gen_plant_b"):
        s._damage(np.array([lay.index[name]]), np.array([0.9]), 0.0, None, "warhead", ev, rng)
    t = 0.0
    s.step(t, 0.02, ev, rng)
    assert s.svc.power == "UPS" and s.svc.c2 == "PRIMARY" and not s.offline_sites()
    while t < 25.0:
        t += 0.02
        s.step(t, 0.02, ev, rng)
    assert s.svc.power == "OFF"
    assert {"eo_ir", "esm", "jammer"} <= s.offline_sites()
    assert s.svc.c2 == "HANDOVER" and s.interceptor_hold()  # TOC dark -> alternate TOC taking over
    assert s.svc.comms == "REROUTE" and "radar_ridge" in s.offline_sites()
    while t < 60.0:
        t += 0.02
        s.step(t, 0.02, ev, rng)
    assert s.svc.c2 == "ALTERNATE" and not s.interceptor_hold()
    assert s.svc.comms == "BACKUP" and "radar_ridge" not in s.offline_sites()
    assert s.extra_c2_latency_s() == pytest.approx(1.8)
    s.alt_toc_alive = False
    s.step(t + 0.02, 0.02, ev, rng)
    assert s.svc.c2 == "LOST" and s.interceptor_hold()
    kinds = [(e["service"], e["state"]) for e in ev if e["type"] == "SERVICE_STATE"]
    assert ("power", "OFF") in kinds and ("c2", "ALTERNATE") in kinds


def test_fob_scenario_deterministic_and_scored():
    cfg = load_scenario(FOB)
    cfg.duration_s = 12.0
    cfg.record_telemetry = True
    a = run_episode(cfg)
    b = run_episode(cfg)
    assert a.logical_hash == b.logical_hash
    m = a.metrics
    assert "installation" in m and m["installation"]["structures_total"] >= 50
    assert 0.0 <= m["dal_value_destroyed"] <= 1.0
    eng = SimEngine(load_scenario(FOB))
    # sensors are on graded ground and see over the cantonment except where buildings mask them
    assert eng.layout is not None and eng.installation is not None


def test_no_installation_is_unchanged():
    cfg = load_scenario(ROOT / "scenarios" / "baseline_m1.yaml")
    cfg.duration_s = 5.0
    r = run_episode(cfg)
    assert "installation" not in r.metrics
    eng = SimEngine(cfg)
    assert eng.layout is None and eng.endgame.installation is None
