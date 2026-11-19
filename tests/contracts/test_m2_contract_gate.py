"""M2 pre-run contract gate: < 2 s, catches budget / schema / sandbox / launch-box / target errors."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from cuas_sim.red_team.contract_gate import check_candidate, run_contract_gate
from cuas_sim.red_team.runner import bind_params
from cuas_sim.red_team.strategy_agent import diagnose, initial_candidate, mutate

REPO = Path(__file__).resolve().parents[2]
SUITE = yaml.safe_load((REPO / "scenarios/gauntlet/tier3_dev.yaml").read_text())


def _write(tmp_path, raw, name="c.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(raw))
    return p


def test_gate_accepts_gen01_under_2s(tmp_path):
    r = run_contract_gate(REPO, candidate_paths=[_write(tmp_path, initial_candidate())], check_git=False)
    assert r["ok"], r["errors"]
    assert r["elapsed_s"] < 2.0


def test_gate_rejects_violations():
    base = initial_candidate()
    over = copy.deepcopy(base)
    over["red"]["platforms"] += [copy.deepcopy(over["red"]["platforms"][0]) for _ in range(2)]
    assert any("budget" in e for e in check_candidate(over, SUITE))
    xy = copy.deepcopy(base)
    xy["red"]["platforms"][0]["policy_params"]["target_xy"] = [5000.0, 2500.0]
    assert any("target_xy forbidden" in e for e in check_candidate(xy, SUITE))
    box = copy.deepcopy(base)
    box["red"]["platforms"][0]["x"] = 2600.0  # pushing the launch point east toward Blue
    assert any("launch box" in e for e in check_candidate(box, SUITE))
    pol = copy.deepcopy(base)
    pol["red"]["platforms"][0]["policy"] = "no_such_policy"
    assert any("unregistered policy" in e for e in check_candidate(pol, SUITE))
    tune_box = copy.deepcopy(base)
    tune_box["red"]["platforms"][0]["x"] = "$sx"
    tune_box["param_ranges"]["sx"] = [1500.0, 2400.0]
    assert any("tunable range can move launch" in e for e in check_candidate(tune_box, SUITE))
    unused = copy.deepcopy(base)
    unused["param_ranges"]["ghost"] = [0.0, 1.0]
    assert any("never used" in e for e in check_candidate(unused, SUITE))


def test_bind_params_placeholders():
    obj = {"a": "$x", "b": "-$x", "c": "$x*2", "d": ["$y"], "e": "plain"}
    assert bind_params(obj, {"x": 1.5, "y": 3.0}) == {"a": 1.5, "b": -1.5, "c": 3.0, "d": [3.0], "e": "plain"}


def test_every_agent_mutation_passes_gate():
    fake_aar = {
        "loss_frac": {"INTERCEPTOR": 0.3, "SHORAD": 0.3, "CFIT": 0.1},
        "loss_by_role": {"strike": {"INTERCEPTOR": 3, "SHORAD": 3, "WARHEAD_EXPENDED": 4}},
        "mean_damage_by_site_role": {"radar": 0.9, "launcher": 0.1},
    }
    c = initial_candidate()
    assert check_candidate(c, SUITE) == []
    for name in [
        "retarget_second_strike_launcher",
        "add_radiating_decoy",
        "reroute_around_shorad",
        "add_fpv_quad_launcher",
        "stagger_waves",
        "switch_one_strike_low",
        "raise_low_band",
    ]:
        c = mutate(c, name)
        assert check_candidate(c, SUITE) == [], (name, check_candidate(c, SUITE))
    assert diagnose(fake_aar, initial_candidate())[0][0] == "retarget_second_strike_launcher"
