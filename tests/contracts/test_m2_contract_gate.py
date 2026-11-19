"""M2 pre-run contract gate must finish < 2 s and catch budget/schema errors."""

from __future__ import annotations

from pathlib import Path

import yaml

from cuas_sim.red_team.contract_gate import run_contract_gate


REPO = Path(__file__).resolve().parents[2]


def test_contract_gate_accepts_gen01(tmp_path):
    src = REPO / "scenarios/candidates/gen01_wave.yaml"
    assert src.exists()
    r = run_contract_gate(REPO, candidate_paths=[src], skip_lint=False)
    assert r["ok"], r["errors"]
    assert r["elapsed_s"] < 2.0


def test_contract_gate_rejects_over_budget(tmp_path):
    p = tmp_path / "bad.yaml"
    raw = yaml.safe_load((REPO / "scenarios/candidates/gen01_wave.yaml").read_text())
    raw["red"]["budget"] = 1000
    p.write_text(yaml.safe_dump(raw))
    r = run_contract_gate(REPO, candidate_paths=[p], skip_lint=True)
    assert not r["ok"]
    assert any("budget" in e for e in r["errors"])


def test_aar_compiler_smoke():
    from cuas_sim.command.schemas import ScenarioConfig
    from cuas_sim.core.engine import run_episode
    from cuas_sim.red_team.aar import compile_aar, score_from_metrics
    import yaml

    suite = yaml.safe_load((REPO / "scenarios/gauntlet/tier1_dev.yaml").read_text())
    cand = yaml.safe_load((REPO / "scenarios/candidates/gen01_wave.yaml").read_text())
    from cuas_sim.red_team.runner import build_scenario

    cfg = build_scenario(suite, suite["blue_orders"][0], cand["red"], seed=1, record=False)
    # Shorten for test speed
    cfg.duration_s = 20.0
    result = run_episode(cfg)
    aar = compile_aar(result, cfg)
    assert "loss_breakdown" in aar
    assert "metrics" in aar
    assert isinstance(score_from_metrics(aar["metrics"]), float)
