"""M5-scale: calibrated parameters lie inside the documented open-source ranges (docs/CALIBRATION.md) and the
calibrated behaviours (OWA dive acceleration, FPV endurance, INS drift, RF-link failsafe, burst gun) hold."""

from __future__ import annotations

import numpy as np
import pytest

from cuas_sim.core.enums import AltMode, Mode, PlatformType, Team
from cuas_sim.core.state import WorldState
from cuas_sim.platforms.intent import Intent
from cuas_sim.platforms.profiles import OSINT_2026, PROFILES, KMH
from cuas_sim.platforms.vector_kinematics import ProfileTable, step_fixed_wing_vec, step_quad_vec
from cuas_sim.systems.comms_ew import CommsEWSystem

# (profile, field, lo, hi) -- open-source ranges, SI units
RANGES = [
    ("owa_shahed136", "v_cruise", 160 * KMH, 220 * KMH), ("owa_shahed136", "v_max", 180 * KMH, 220 * KMH),
    ("owa_shahed136", "v_dive", 300 * KMH, 400 * KMH), ("owa_shahed136", "warhead_kg", 30, 90),
    ("owa_shahed136", "mass_kg", 180, 240), ("owa_shahed136", "span_m", 2.4, 3.0),
    ("owa_shahed136", "unit_cost", 20_000, 193_000), ("owa_shahed136", "rcs_m2", 0.01, 2.2),
    ("decoy_gerbera", "v_max", 140 * KMH, 165 * KMH), ("decoy_gerbera", "mass_kg", 5, 18),
    ("decoy_gerbera", "rcs_m2", 0.05, 2.9), ("decoy_gerbera", "unit_cost", 5_000, 15_000),
    ("lm_lancet3", "v_cruise", 80 * KMH, 110 * KMH), ("lm_lancet3", "v_dive", 280 * KMH, 310 * KMH),
    ("lm_lancet3", "warhead_kg", 1, 5), ("lm_lancet3", "endurance_s", 30 * 60, 60 * 60),
    ("fpv_rf", "v_max", 120 * KMH, 250 * KMH), ("fpv_rf", "endurance_s", 5 * 60, 10 * 60),
    ("fpv_rf", "warhead_kg", 0.3, 2.6), ("fpv_rf", "unit_cost", 200, 1_000), ("fpv_rf", "failsafe_s", 1.0, 1.5),
    ("fpv_rf", "rcs_m2", 0.005, 0.06),
]


@pytest.mark.parametrize("name,fld,lo,hi", RANGES)
def test_profile_in_documented_range(name, fld, lo, hi):
    assert lo <= getattr(PROFILES[name], fld) <= hi


def test_blue_calibration_in_documented_range():
    s = OSINT_2026.shorad
    assert s["muzzle_mps"] == pytest.approx(1050.0)
    assert 3000 <= s["max_range_m"] <= 4000 and s["ammo"] == 252 and s["n_sub"] == 152
    assert 7 <= s["rounds_per_burst"] <= 40 and s["rof_rpm"] == pytest.approx(1000.0)
    assert s["sigma_disp_rad"] <= 1.0e-3 + 1e-12
    ix = OSINT_2026.interceptor
    vmax = ix["v_launch"] + ix["boost_accel_mps2"] * ix["boost_time_s"]
    assert 555 * KMH * 0.9 <= vmax <= 595 * KMH * 1.1  # Coyote Block 2 class 555-595 km/h
    assert 100_000 <= ix["unit_cost"] <= 125_000
    from cuas_sim.systems.radar import snr, swerling1_pd
    pd5 = swerling1_pd(snr(5000.0, 0.01, 1.0, OSINT_2026.radar["K_radar"], 0.0))
    assert pd5 == pytest.approx(0.5, abs=0.01)  # R50(0.01 m^2) = 5 km (<= vendor 10 km nano-UAV max)


def _one(profile: str, ptype, z=1500.0, v=None):
    st = WorldState(capacity=8)
    i = st.allocate_slot()
    p = PROFILES[profile]
    st.alive[i] = True
    st.team[i] = Team.RED
    st.platform_type[i] = ptype
    v = p.v_cruise if v is None else v
    st.pos[i] = (0.0, 0.0, z)
    st.vel[i] = (v, 0.0, 0.0)
    st.speed[i] = v
    st.energy[i] = 1.0
    st.throttle[i] = 0.8
    P = ProfileTable(8)
    P.set(i, p)
    return st, i, P


class _Flat:
    def elevation(self, x, y):
        return np.zeros_like(np.asarray(x, float))


def test_shahed_cruise_then_dive_accelerates():
    st, i, P = _one("owa_shahed136", PlatformType.FIXED_WING)
    idx = np.array([i])
    ev = []
    cruise = Intent(0.0, 1500.0, int(AltMode.ASL), PROFILES["owa_shahed136"].v_cruise, "cruise")
    for _ in range(1500):
        step_fixed_wing_vec(st, idx, [cruise], _Flat(), np.zeros((1, 3)), 0.02, ev, P)
    assert 45.0 <= st.speed[i] <= 52.0  # ~180 km/h cruise, never above ~185 km/h level
    dive = Intent(0.0, 0.0, int(AltMode.ASL), 50.0, "dive", -1.05)
    vmax = 0.0
    for _ in range(1200):
        if not st.alive[i]:
            break
        step_fixed_wing_vec(st, idx, [dive], _Flat(), np.zeros((1, 3)), 0.02, ev, P)
        vmax = max(vmax, float(st.speed[i]))
    assert 75.0 <= vmax <= 115.0  # reported terminal dive ~90 m/s (320-400 km/h)


def test_fpv_battery_endurance():
    st, i, P = _one("fpv_rf", PlatformType.QUAD, z=50.0)
    idx = np.array([i])
    it = Intent(0.0, 50.0, int(AltMode.ASL), PROFILES["fpv_rf"].v_cruise, "cruise")
    t = 0.0
    while st.alive[i] and t < 1200:
        step_quad_vec(st, idx, [it], _Flat(), np.zeros((1, 3)), 0.05, [], P)
        t += 0.05
    assert 5 * 60 <= t <= 11 * 60


def test_fpv_rf_link_failsafe_drop_and_fiber_immune():
    st = WorldState(capacity=8)
    j = st.allocate_slot()
    a = st.allocate_slot()
    b = st.allocate_slot()
    for s, team in ((j, Team.BLUE), (a, Team.RED), (b, Team.RED)):
        st.alive[s] = True
        st.team[s] = team
    st.pos[j] = (0, 0, 10)
    st.pos[a] = (800, 0, 50)
    st.pos[b] = (800, 10, 50)
    ew = CommsEWSystem(physical=True)
    ew.ensure_capacity(8)
    ew.jammer_ids = [j]
    ew.jam_bearing[j] = 0.0
    ew.link_type[a] = 1  # RF
    ew.link_type[b] = 2  # fiber
    ew.gcs_pos[a] = ew.gcs_pos[b] = (6000, 0, 2)
    ev = []
    rng = np.random.default_rng(0)
    for _ in range(100):
        ew.step(st, None, rng, ev, 0.02)
    assert ew.failsafe[a] and not ew.failsafe[b]
    assert any(e["type"] == "FAILSAFE_DROP" and e["entity_id"] == a for e in ev)


def test_ins_drift_grows_not_instant_kill():
    st = WorldState(capacity=4)
    j = st.allocate_slot()
    i = st.allocate_slot()
    st.alive[[j, i]] = True
    st.team[j], st.team[i] = Team.BLUE, Team.RED
    st.pos[j] = (0, 0, 10)
    st.pos[i] = (2000, 0, 1000)
    ew = CommsEWSystem(physical=True)
    ew.ensure_capacity(4)
    ew.jammer_ids = [j]
    ew.jam_bearing[j] = 0.0
    ew.gnss_js_tol_db[i] = 28.0
    ew.ins_bias_mps2[i] = 0.005
    rng = np.random.default_rng(1)
    errs = []
    for k in range(3000):  # 60 s
        ew.step(st, None, rng, [], 0.02)
        if k in (1499, 2999):
            errs.append(float(np.linalg.norm(st.nav_pos[i] - st.pos[i])))
    assert st.gnss_jammed[i] and st.alive[i]
    assert errs[1] > errs[0] and errs[1] < 100.0  # grows (~0.5 b t^2 + VRW), metres not kilometres in 60 s


def test_capacity_auto_and_default():
    from cuas_sim.core.engine import SimEngine, load_scenario
    e = SimEngine(load_scenario("scenarios/fob_m5.yaml"))
    assert e.capacity == 64 and not e.vector
    e = SimEngine(load_scenario("scenarios/saturation_120.yaml"))
    assert e.capacity >= 132 and e.vector and e.state.pos.shape[0] == e.capacity


def test_calibrated_gun_fires_bursts():
    from cuas_sim.systems.shorad import ShoradParams, ShoradTurret
    sp = ShoradParams(**OSINT_2026.shorad)
    tur = ShoradTurret(site_id=0, params=sp)
    assert tur.tof_at(3000.0) > 3000.0 / 1050.0  # decelerating projectile
    st = WorldState(capacity=4)
    st.allocate_slot()
    st.alive[0] = True
    st.ammo[0] = sp.ammo
    tr = {"slot": 1, "pos": np.array([1500.0, 0.0, 200.0]), "vel": np.array([-50.0, 0.0, 0.0]), "fc_lock": True}
    tur.az = 0.0
    tur.el = float(np.arctan2(200, 1500))
    bursts = []
    ev = []
    for k in range(100):
        bursts += tur.step(st, [tr], {"wcs": 2}, np.zeros(2), np.random.default_rng(k), ev, k * 0.02, 0.02)
        if bursts:
            break
    assert len(bursts) == sp.rounds_per_burst and st.ammo[0] == sp.ammo - sp.rounds_per_burst
    assert all(b["a_proj"] is None for b in bursts)
