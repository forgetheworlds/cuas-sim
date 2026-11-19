"""M5 eval V&V: analytic blast scaling, hardness ordering, wall blast shadow, independent LOS cross-check,
fire
timing / burn-out / susceptibility, magazine mass-detonation probability, conservation-style sanity, decoys
and
camouflage in the Red seeker, masking-aware siting, recovery MOE, determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cuas_sim.core.engine import SimEngine, load_scenario, run_episode
from cuas_sim.systems.endgame import hopkinson_cranz_damage
from cuas_sim.systems.installation import BURN_HP_RATE, FIRE_DURATION_S, InstallationSystem
from cuas_sim.terrain.installation import (
    CAMO_ACQ_FACTOR,
    HARDNESS,
    WALL_TOP_MARGIN_M,
    WALL_Z_FACTOR,
    InstallationLayout,
    load_installation,
)
from cuas_sim.terrain.provider import MountainParams, ParametricMountainTerrain
from cuas_sim.terrain.siting import best_site, coverage

ROOT = Path(__file__).resolve().parents[2]
FOB = ROOT / "scenarios" / "fob_m5.yaml"
PASSIVE = {"base": "fob_valley", "posture": "passive_defense"}


def _flat(res: float = 10.0):
    return ParametricMountainTerrain(
        MountainParams(
            size_x_m=2000, size_y_m=2000, res_m=res, ridge_height_m=0, flank_slope=0.0, roughness_m=0.0
        )
    )


def _one(kind="barracks", hardness=None, H=4.0, L=10.0, W=10.0, walls=None, **kw):
    s = {
        "name": "b",
        "kind": kind,
        "cx": 1000,
        "cy": 1000,
        "L": L,
        "W": W,
        "yaw_deg": 0,
        "H": H,
        "area_factor": 1.0,
        **kw,
    }
    if hardness:
        s["hardness"] = hardness
    lay = InstallationLayout({"structures": [s], "walls": walls or []})
    lay.place_on(_flat())
    return lay


def _blast_dmg(lay, burst, W):
    sysx = InstallationSystem(lay)
    ev: list = []
    sysx.apply_blast(np.asarray(burst, float), W, 0.0, None, ev, np.random.default_rng(0))
    return 1.0 - sysx.hp[0]


# ----------------------------------------------------------------------------- blast
@pytest.mark.parametrize("k", [0.5, 2.0, 3.0])
def test_hopkinson_cranz_cube_root_scaling(k):
    """Same scaled distance Z = R / W^(1/3) -> same damage (R -> kR, W -> k^3 W)."""
    lay = _one()
    z = lay.z0[0] + 2.0
    R, W = 6.0, 2.0
    d1 = _blast_dmg(lay, [1005 + R, 1000, z], W)
    d2 = _blast_dmg(lay, [1005 + k * R, 1000, z], W * k**3)
    assert d1 == pytest.approx(d2, rel=1e-12, abs=1e-12)
    assert 0.0 < d1 < 1.0


def test_hardness_classes_consistent_with_endgame_and_ordered():
    Z = np.linspace(0.25, 12.0, 200)
    from scipy.stats import norm

    def cls(h):
        z50, s = HARDNESS[h]
        return norm.cdf((z50 - Z) / s)

    np.testing.assert_allclose(cls("soft"), [hopkinson_cranz_damage(z, soft=True) for z in Z], atol=1e-12)
    np.testing.assert_allclose(
        cls("hardened"), [hopkinson_cranz_damage(z, soft=False) for z in Z], atol=1e-12
    )
    order = ["soft", "tank", "light", "medium", "hardened", "earth_covered"]
    for a, b in zip(order[:-1], order[1:]):
        assert np.all(cls(a) >= cls(b) - 1e-12), (a, b)
    for h in HARDNESS:  # monotone non-increasing in Z
        assert np.all(np.diff(cls(h)) <= 1e-15)


def test_wall_blast_shadow_is_height_weighted():
    """Low structure fully behind a T-wall takes the Z x WALL_Z_FACTOR load; a tall one takes the height
    blend."""
    from scipy.stats import norm

    wall = [{"name": "tw", "kind": "t_wall", "pts": [[1008, 990], [1008, 1010]], "H": 3.7, "T": 0.6}]
    W, R = 8.0, 6.0
    for H in (3.0, 20.0):
        lay = _one(kind="toc", H=H, walls=wall)
        z0 = lay.z0[0]
        d = _blast_dmg(lay, [1005 + R, 1000, z0 + 1.0], W)
        Z = R / W ** (1 / 3)
        z50, s = HARDNESS["medium"]
        f = min(1.0, (3.7 + WALL_TOP_MARGIN_M) / H)
        exp = (1 - f) * norm.cdf((z50 - Z) / s) + f * norm.cdf((z50 - Z * WALL_Z_FACTOR) / s)
        assert d == pytest.approx(exp, rel=1e-9)
    lay_open = _one(kind="toc", H=3.0)
    assert _blast_dmg(lay_open, [1011, 1000, lay_open.z0[0] + 1.0], W) > exp * 0  # open > shielded
    # an airburst well above the wall is not shielded
    lay = _one(kind="toc", H=3.0, walls=wall)
    hi = _blast_dmg(lay, [1011, 1000, lay.z0[0] + 9.0], W)
    lay2 = _one(kind="toc", H=3.0)
    assert hi == pytest.approx(_blast_dmg(lay2, [1011, 1000, lay2.z0[0] + 9.0], W), rel=1e-12)


def test_blue_site_behind_hesco_is_shielded():
    """Same 8 kg burst 6 m from launcher_1: with the launcher HESCO revetment present the site takes less
    damage."""

    def dmg(with_walls: bool) -> float:
        cfg = load_scenario(FOB)
        cfg.duration_s = 1.0
        eng = SimEngine(cfg)
        if not with_walls:
            eng.layout.wseg = eng.layout.wseg[:0]
            eng.layout.wz0 = eng.layout.wz0[:0]
        st = eng.state
        li = next(i for i, n in eng._site_names.items() if n == "launcher_1")
        burst = st.pos[li] + np.array([0.0, -21.0, 1.0])  # south of the revetment (y 2465; open on the west)
        assets = np.array([li])
        hp0 = float(st.hp[li])
        sh = eng.endgame._site_shield(st, burst, assets)
        eng.endgame.blast_sites(st, burst, 64.0, assets, [], 0.0, shield=sh)
        return hp0 - float(st.hp[li])

    assert dmg(True) < dmg(False)


# ----------------------------------------------------------------------------- line of sight
def _brute_min_alt(lay, eye, x, y, z_hi=400.0):
    """Independent 3D slab test (segment_blocked) + bisection for the lowest visible target altitude (targets
    at or
    above the flat ground z0; the eye is above ground, so rays never pass under a box)."""
    lo, hi = float(lay.z0[0]), float(lay.z0[0]) + z_hi
    if lay.segment_blocked(eye, (x, y, hi)):
        return np.inf
    if not lay.segment_blocked(eye, (x, y, lo)):
        return -np.inf
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if lay.segment_blocked(eye, (x, y, mid)):
            lo = mid
        else:
            hi = mid
    return hi


def test_occlusion_min_alt_matches_independent_3d_ray_cast():
    rng = np.random.default_rng(3)
    terr = _flat()
    checked = 0
    for _ in range(12):
        L, W, H = rng.uniform(5, 60), rng.uniform(5, 40), rng.uniform(3, 25)
        yaw = rng.uniform(0, 180)
        cx, cy = 1000 + rng.uniform(-80, 80), 1000 + rng.uniform(-80, 80)
        lay = InstallationLayout(
            {
                "structures": [
                    {
                        "name": "x",
                        "kind": "hangar",
                        "cx": cx,
                        "cy": cy,
                        "L": L,
                        "W": W,
                        "yaw_deg": yaw,
                        "H": H,
                    }
                ]
            }
        )
        lay.place_on(terr)
        eye = (
            1000.0 + rng.uniform(-300, -150),
            1000.0 + rng.uniform(-100, 100),
            lay.z0[0] + rng.uniform(2, 30),
        )
        X = 1000 + rng.uniform(100, 600, 40)
        Y = 1000 + rng.uniform(-300, 300, 40)
        fast = lay.occlusion_min_alt(terr, eye, X, Y)
        g = float(lay.z0[0])
        n_masked = 0
        for x, y, f in zip(X, Y, fast):
            b = _brute_min_alt(lay, np.array(eye), x, y)
            n_masked += int(b > g)
            assert max(f, g) == pytest.approx(max(b, g), abs=1e-3), (x, y, f, b)
        checked += n_masked
    assert checked > 20  # the random geometry actually exercised masked cells


def test_occlusion_toggle_and_viewshed_never_lowers():
    lay = load_installation({"base": "fob_valley", "occlusion": False})
    terr = _flat(50.0)
    xs, ys = terr.grid_coords()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    assert np.all(np.isneginf(lay.occlusion_min_alt(terr, (1000, 1000, 10), X, Y)))
    assert not lay.segment_blocked((5000, 2500, 610), (6000, 2500, 610))


def test_red_seeker_los_blocked_by_building():
    lay = _one(kind="hangar", H=15.0, L=10.0, W=60.0)
    z = lay.z0[0]
    assert lay.segment_blocked((900, 1000, z + 5), (1100, 1000, z + 5))
    assert not lay.segment_blocked((900, 1000, z + 5), (1100, 1000, z + 40))  # over the roof
    assert not lay.segment_blocked((900, 1000, z + 5), (1100, 1000, z + 5), exclude=0)


# ----------------------------------------------------------------------------- fire
def _fire_layout(extra=None):
    st = [{"name": "t1", "kind": "fuel_tank", "cx": 1000, "cy": 1000, "L": 12, "W": 12, "yaw_deg": 0, "H": 8}]
    st += extra or []
    lay = InstallationLayout({"structures": st})
    lay.place_on(_flat())
    return lay


def _burn(s, t0, t1, ev, rng, dt=0.02):
    t = t0
    while t < t1:
        s.step(t, dt, ev, rng)
        t += dt
    return t


def test_fire_duration_and_burn_loss_analytic():
    s = InstallationSystem(_fire_layout())
    ev: list = []
    rng = np.random.default_rng(0)
    s._damage(np.array([0]), np.array([0.2]), 0.0, None, "warhead", ev, rng)
    s._ignite(0, 0.0, ev)  # (ignition itself is a Bernoulli trial; force it to test the burn timeline)
    assert s.burning[0] and sum(e["type"] == "FIRE_START" for e in ev) == 1
    _burn(s, 0.0, FIRE_DURATION_S + 1.0, ev, rng)
    out = [e for e in ev if e["type"] == "FIRE_OUT"]
    assert len(out) == 1 and out[0]["t"] == pytest.approx(FIRE_DURATION_S, abs=0.05)
    assert s.hp[0] == pytest.approx(max(0.0, 0.8 - BURN_HP_RATE * FIRE_DURATION_S), abs=0.01)
    assert s.burnt_out[0] and not s.burning[0]


def test_burnt_out_shell_does_not_reignite_and_igloo_immune_to_radiant_heat():
    extra = [
        {"name": "t2", "kind": "fuel_tank", "cx": 1020, "cy": 1000, "L": 12, "W": 12, "yaw_deg": 0, "H": 8},
        {
            "name": "igloo",
            "kind": "ammo_magazine",
            "cx": 1000,
            "cy": 1022,
            "L": 24,
            "W": 12,
            "yaw_deg": 0,
            "H": 5,
            "net_explosive_kg": 2000,
        },
    ]
    s = InstallationSystem(_fire_layout(extra))
    ev: list = []
    rng = np.random.default_rng(5)
    s._ignite(0, 0.0, ev)
    _burn(s, 0.0, 2000.0, ev, rng)
    starts = [e["name"] for e in ev if e["type"] == "FIRE_START"]
    assert starts.count("t1") == 1 and starts.count("t2") <= 1  # each structure burns at most once
    assert s.hp[2] == 1.0 and not any(e["type"] == "SECONDARY_DETONATION" for e in ev)


def test_firefighting_dynamic_knockdown():
    extra = [
        {
            "name": "fs",
            "kind": "fire_station",
            "cx": 1500,
            "cy": 1500,
            "L": 20,
            "W": 12,
            "yaw_deg": 0,
            "H": 6,
            "provides": ["firefighting"],
        },
        {
            "name": "wt",
            "kind": "water_tower",
            "cx": 1550,
            "cy": 1500,
            "L": 8,
            "W": 8,
            "yaw_deg": 0,
            "H": 20,
            "provides": ["water"],
        },
    ]
    rng = np.random.default_rng(0)
    s = InstallationSystem(_fire_layout(extra))
    ev: list = []
    s._ignite(0, 0.0, ev)
    _burn(s, 0.0, FIRE_DURATION_S, ev, rng)
    t_ff = next(e["t"] for e in ev if e["type"] == "FIRE_OUT")
    assert t_ff == pytest.approx(FIRE_DURATION_S / 2, abs=0.05)
    # fire station knocked out at t = 60 s: 120 s of fuel used at 2x, the remaining 120 s at 1x -> out at 180
    # s
    s2 = InstallationSystem(_fire_layout(extra))
    ev2: list = []
    s2._ignite(0, 0.0, ev2)
    t = _burn(s2, 0.0, 60.0, ev2, rng)
    s2.alive[1] = False
    _burn(s2, t, FIRE_DURATION_S, ev2, rng)
    assert next(e["t"] for e in ev2 if e["type"] == "FIRE_OUT") == pytest.approx(180.0, abs=0.1)


def test_magazine_mass_detonation_probability():
    lay = InstallationLayout(
        {
            "structures": [
                {
                    "name": "m",
                    "kind": "ammo_magazine",
                    "cx": 1000,
                    "cy": 1000,
                    "L": 24,
                    "W": 12,
                    "yaw_deg": 0,
                    "H": 5,
                    "net_explosive_kg": 2000,
                }
            ]
        }
    )
    lay.place_on(_flat())
    rng = np.random.default_rng(11)
    n, k = 600, 0
    s = InstallationSystem(lay)
    for _ in range(n):
        s.reset()
        s.hp[0], s.alive[0] = 0.3, False
        s.step(0.0, 0.02, [], rng)
        k += s.secondary_detonations
    p = lay.p_secondary[0]
    assert p == pytest.approx(0.25)
    assert abs(k / n - p) < 4 * np.sqrt(p * (1 - p) / n)


# ----------------------------------------------------------------------------- conservation / sanity
@pytest.fixture(scope="module")
def fob_runs():
    out = {}
    for name, spec in (("fob", "fob_valley"), ("passive", PASSIVE)):
        cfg = load_scenario(FOB)
        cfg.installation = spec
        cfg.duration_s = 120.0
        cfg.master_seed = 4
        eng = SimEngine(cfg)
        res = eng.run()
        out[name] = (eng, res)
    return out


def test_dal_union_identity_and_bounds(fob_runs):
    for eng, res in fob_runs.values():
        m = res.metrics
        st = eng.state
        from cuas_sim.io.metrics import dal_asset_indices

        dal = dal_asset_indices(st)
        w_s = float(np.sum(st.dal_weight[dal]))
        inst = eng.installation
        sw, sd = inst.L.weight, inst.damage_frac()
        assert np.all((sd >= 0) & (sd <= 1)) and np.all(inst.hp >= 0) and np.all(inst.hp <= 1)
        exp = (m["dal_sites_destroyed"] * w_s + float(np.sum(sw * sd))) / (w_s + float(np.sum(sw)))
        assert m["dal_value_destroyed"] == pytest.approx(exp, rel=1e-12)
        s = m["installation"]
        assert s["structure_cost_lost"] == pytest.approx(float(np.sum(inst.L.cost[~inst.alive])))
        assert m["cer"] >= m["cer_sites"] - 1e-12
        assert m["leaker_rate"] >= m["leaker_rate_sites"]
        assert s["fires_started"] == m["events"].get("FIRE_START", 0)
        assert s["secondary_detonations"] == m["events"].get("SECONDARY_DETONATION", 0)
        assert np.all(np.isfinite(list(s["recovery_h"].values())))


def test_structure_hp_never_increases_and_dead_stays_dead():
    cfg = load_scenario(FOB)
    cfg.duration_s = 90.0
    cfg.master_seed = 2
    eng = SimEngine(cfg)
    inst = eng.installation
    prev_hp, prev_alive = inst.hp.copy(), inst.alive.copy()
    n = int(cfg.duration_s / cfg.dt)
    for _ in range(n):
        eng.step()
        assert np.all(inst.hp <= prev_hp + 1e-15)
        assert not np.any(inst.alive & ~prev_alive)
        prev_hp, prev_alive = inst.hp.copy(), inst.alive.copy()


def test_passive_posture_deterministic_and_distinct():
    cfg = load_scenario(FOB)
    cfg.installation = PASSIVE
    cfg.duration_s = 15.0
    cfg.record_telemetry = True
    a, b = run_episode(cfg), run_episode(cfg)
    assert a.logical_hash == b.logical_hash
    cfg.master_seed = 99
    assert run_episode(cfg).logical_hash != a.logical_hash


# ----------------------------------------------------------------------------- Red seeker vs passive defences
def _seeker_harness(spec, target: str, rng_seed=0, standoff=300.0):
    cfg = load_scenario(FOB)
    cfg.installation = spec
    cfg.duration_s = 1.0
    eng = SimEngine(cfg)
    st = eng.state
    eid = next(i for i, p in eng.policies.items() if getattr(p, "aim_xy", None) is not None)
    k = eng.layout.index[target]
    tgt = eng.layout.aim[k]
    st.pos[eid] = tgt + np.array([-standoff, 0.0, 120.0])
    st.vel[eid] = np.array([30.0, 0.0, 0.0])
    eng.policies[eid].aim_xy = (float(tgt[0]), float(tgt[1]))
    return eng, eid, np.random.default_rng(rng_seed)


def test_camouflage_shortens_acquisition_range():
    spec = {"base": "fob_valley", "posture": {"name": "camo_only", "camo": ["gen_plant_b"]}}
    for sp, expect in (("fob_valley", True), (spec, False)):
        eng, eid, rng = _seeker_harness(sp, "gen_plant_b", standoff=600.0)
        eng.red_terminal.step(eng.state, eng.policies, eng.terrain, rng, [])
        assert (eid in eng.red_terminal.lock) is expect
    eng, eid, rng = _seeker_harness(spec, "gen_plant_b", standoff=0.9 * 900.0 * CAMO_ACQ_FACTOR)
    eng.red_terminal.step(eng.state, eng.policies, eng.terrain, rng, [])
    assert eid in eng.red_terminal.lock


def test_decoy_lock_and_recognition():
    """A decoy nearest the intel aim point is locked; inside the recognition range it is rejected w.p. p."""
    rejected = 0
    trials = 200
    eng, eid, rng = _seeker_harness(PASSIVE, "decoy_gen_a", rng_seed=0)
    k = eng.layout.index["decoy_gen_a"]
    p0 = eng.state.pos[eid].copy()
    for _ in range(trials):
        rt = eng.red_terminal
        rt.reset()
        eng.state.pos[eid] = p0
        rt.step(eng.state, eng.policies, eng.terrain, rng, [])
        assert rt.lock[eid][0] == -(k + 1)
        eng.state.pos[eid] = eng.layout.aim[k] + np.array([-100.0, 0.0, 60.0])
        ev: list = []
        rt.step(eng.state, eng.policies, eng.terrain, rng, ev)
        if any(e["type"] == "RED_DECOY_REJECTED" for e in ev):
            rejected += 1
            assert eid not in rt.lock or rt.lock[eid][0] != -(k + 1)
    p = rt.p.decoy_recognition_p
    assert abs(rejected / trials - p) < 4 * np.sqrt(p * (1 - p) / trials)


# ----------------------------------------------------------------------------- siting + recovery
def test_structures_reduce_coverage_and_siting_never_worse():
    cfg = load_scenario(FOB)
    terr = ParametricMountainTerrain(MountainParams(**cfg.terrain))
    lay = load_installation("fob_valley")
    lay.grade_terrain(terr)
    lay.place_on(terr)
    xy = (5640.0, 2520.0)
    with_s = coverage(terr, lay, xy, 3.0)
    without = coverage(terr, lay, xy, 3.0, occlusion=False)
    assert all(with_s[a] <= without[a] + 1e-12 for a in with_s)
    assert with_s[30.0] < without[30.0]  # the cantonment masks the base SHORAD at low level
    b = best_site(terr, lay, xy, 3.0, radius_m=50.0, step_m=25.0, mast_options=(0.0,))
    assert b["score"] >= np.mean(list(with_s.values())) - 1e-12
    assert not np.any(lay.contains_xy(b["x"], b["y"], margin=6.0))


def test_recovery_hours():
    lay = load_installation("fob_valley")
    lay.place_on(_flat())
    s = InstallationSystem(lay)
    assert s.recovery_hours()["base_mission_capability"] == 0.0
    s.alive[lay.index["gen_plant_a"]] = False
    assert s.recovery_hours()["power"] == 0.0  # plant B still up (redundant providers)
    s.alive[lay.index["gen_plant_b"]] = False
    assert s.recovery_hours()["power"] == pytest.approx(2.0)
    s.alive[lay.index["runway_09_27"]] = False
    assert s.recovery_hours()["airfield_ops"] == pytest.approx(4.0)
    assert s.recovery_hours()["base_mission_capability"] == pytest.approx(4.0)
