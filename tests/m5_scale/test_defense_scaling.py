"""defense_scaling: raid-relative Blue inventory (schema, counts, caps, siting, reloads, determinism)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cuas_sim.command.defense_scaling import (
    DefenseScaling,
    apply_overrides,
    plan_inventory,
    resolve_defense,
)
from cuas_sim.core.engine import SimEngine, load_scenario
from cuas_sim.terrain.installation import load_installation
from cuas_sim.terrain.siting import _clear

SAT = "scenarios/saturation_{}.yaml"


def _cfg(n: int, *sets: str):
    return load_scenario(SAT.format(n), list(sets))


def _resolve(cfg):
    return resolve_defense(cfg, load_installation(cfg.installation))


def test_schema_validation():
    with pytest.raises(ValidationError):
        DefenseScaling(mode="ratio", bogus=1)  # unknown keys are rejected
    with pytest.raises(ValidationError):
        DefenseScaling(mode="ratio", interceptors_per_threat=-1)
    with pytest.raises(ValidationError):
        DefenseScaling(mode="ratio", min_guns=5, max_guns=2)
    with pytest.raises(ValidationError):
        DefenseScaling(mode="sometimes")
    with pytest.raises(ValidationError):
        load_scenario(SAT.format(30), ["defense_scaling.rails_per_launcher=0"])
    assert DefenseScaling().mode == "fixed"


@pytest.mark.parametrize(
    "n,ix,launchers,guns,jammers",
    [(30, 44, 2, 4, 1), (60, 96, 4, 8, 2), (120, 192, 8, 15, 3)],
)
def test_inventory_scales_with_raid(n, ix, launchers, guns, jammers):
    cfg = _cfg(n)
    inv = plan_inventory(cfg, cfg.defense_scaling)
    assert (inv["interceptors"], inv["launchers"], inv["guns"], inv["jammers"]) == (
        ix,
        launchers,
        guns,
        jammers,
    )
    assert sum(inv["launcher_loads"]) == ix
    r = _resolve(cfg)
    sites = r.blue.sites
    assert sum((s.rails or 0) + (s.reserve_rounds or 0) for s in sites if s.role == "launcher") == ix
    assert sum(1 for s in sites if s.role == "shorad" and s.ammo) == guns
    assert sum(1 for s in sites if s.role == "jammer" and s.active) == jammers
    # existing emplacements keep their names / DAL weights; added ones are new names
    names = [s.name for s in sites]
    assert len(names) == len(set(names))
    assert {"launcher_1", "shorad_base", "shorad_valley", "jammer", "dal_bunker"} <= set(names)


def test_ratio_scales_interceptors_linearly():
    a = plan_inventory(_cfg(60), _cfg(60, "defense_scaling.interceptors_per_threat=0.5").defense_scaling)
    b = plan_inventory(_cfg(60), _cfg(60, "defense_scaling.interceptors_per_threat=1.0").defense_scaling)
    assert (a["interceptors"], b["interceptors"]) == (24, 48)


def test_decoys_and_fpv_weights():
    cfg = _cfg(60, "defense_scaling.count_decoys=false")
    tc = plan_inventory(cfg, cfg.defense_scaling)["threats"]
    assert tc["t_interceptor"] == tc["strike"]
    cfg = _cfg(60, "defense_scaling.fpv_weight_interceptors=1.0", "defense_scaling.decoy_weight=0.5")
    tc = plan_inventory(cfg, cfg.defense_scaling)["threats"]
    assert tc["t_interceptor"] == tc["strike"] + 0.5 * tc["decoy"] + tc["fpv"]


def test_ratio_zero_edge_case():
    cfg = _cfg(
        30,
        "defense_scaling.interceptors_per_threat=0",
        "defense_scaling.gun_rounds_per_threat=0",
        "defense_scaling.min_jammers=0",
        "defense_scaling.threats_per_jammer=0",
    )
    inv = plan_inventory(cfg, cfg.defense_scaling)
    assert inv["interceptors"] == 0 and inv["launchers"] == 0 and inv["guns"] == 0
    cfg.duration_s = 2.0
    e = SimEngine(cfg)
    assert e.magazine == [] and not e._reserve
    assert all(t.params.ammo == 0 for t in e.shorad_turrets)  # emplacements stay, unarmed
    assert len(e.comms.jammer_ids) == 1  # threats_per_jammer=0 keeps the scenario's jammers
    m = e.run().metrics
    assert m["gun_rounds_fired"] == 0 and m["interceptors_expended"] == 0


def test_caps():
    cfg = _cfg(
        120, "defense_scaling.max_guns=3", "defense_scaling.max_launchers=2", "defense_scaling.max_jammers=1"
    )
    inv = plan_inventory(cfg, cfg.defense_scaling)
    assert inv["guns"] == 3 and inv["launchers"] == 2 and inv["jammers"] == 1
    assert inv["interceptors"] == 2 * 4 * 6  # truncated to what 2 launchers hold
    cfg = _cfg(
        30,
        "defense_scaling.interceptors_per_threat=0",
        "defense_scaling.min_interceptors=10",
        "defense_scaling.min_guns=6",
    )
    inv = plan_inventory(cfg, cfg.defense_scaling)
    assert inv["interceptors"] == 10 and inv["launchers"] == 1 and inv["guns"] == 6


def test_siting_is_deterministic_and_clear():
    cfg = _cfg(120)
    lay = load_installation(cfg.installation)
    a = resolve_defense(cfg, lay).blue.sites
    b = resolve_defense(_cfg(120), load_installation(cfg.installation)).blue.sites
    assert [(s.name, s.x, s.y) for s in a] == [(s.name, s.x, s.y) for s in b]
    added = [s for s in a if "_r" in s.name]
    assert added
    for s in added:
        assert _clear(lay, s.x, s.y, cfg.defense_scaling.site_clearance_m)
    pts = [(s.x, s.y) for s in a]
    for i, p in enumerate(pts):
        for q in pts[i + 1 :]:
            assert (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= 39.9**2


def test_fixed_mode_is_untouched():
    cfg = _cfg(60, "defense_scaling.mode=fixed")
    assert resolve_defense(cfg) is cfg
    legacy = load_scenario("scenarios/fob_m5.yaml")
    assert legacy.defense_scaling is None and resolve_defense(legacy) is legacy


def test_overrides():
    d = apply_overrides({"a": {"b": 1}}, ["a.b=2.5", "x.y.z=true", "s=fixed"])
    assert d == {"a": {"b": 2.5}, "x": {"y": {"z": True}}, "s": "fixed"}
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])


def test_engine_spawns_inventory_and_reloads_launchers():
    cfg = _cfg(30)
    cfg.duration_s = 1.0
    e = SimEngine(cfg)
    assert len(e.magazine) + sum(len(v) for v in e._reserve.values()) == 44
    assert len(e.shorad_turrets) == 4 and sum(t.params.ammo for t in e.shorad_turrets) == 4 * 252
    lid = e.launcher_ids[0]
    n_res = len(e._reserve[lid])
    st = e.state
    st.ammo[lid] = 0  # rails empty -> crew reload from the reserve after launcher_reload_s
    ev: list = []
    e._launcher_reloads(ev)
    assert ev[-1]["type"] == "LAUNCHER_RELOAD_START" and st.ammo[lid] == 0
    st.t = st.t + cfg.defense_scaling.launcher_reload_s
    e._launcher_reloads(ev)
    assert ev[-1]["type"] == "LAUNCHER_RELOADED" and st.ammo[lid] == 4
    assert len(e._reserve[lid]) == n_res - 4


def test_ratio_run_is_deterministic():
    def go():
        cfg = _cfg(30)
        cfg.duration_s = 30.0
        cfg.master_seed = 3
        m = SimEngine(cfg).run().metrics
        return {k: v for k, v in m.items() if isinstance(v, (int, float))}

    assert go() == go()
