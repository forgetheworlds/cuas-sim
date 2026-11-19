"""AAR compiler smoke run on a Tier-1 Dev order (short horizon)."""

from __future__ import annotations

from pathlib import Path

import yaml

from cuas_sim.core.engine import run_episode
from cuas_sim.red_team.aar import compile_aar, score_from_metrics
from cuas_sim.red_team.runner import bind_params, build_scenario, default_params
from cuas_sim.red_team.strategy_agent import initial_candidate

REPO = Path(__file__).resolve().parents[2]


def test_aar_compiler_smoke():
    suite = yaml.safe_load((REPO / "scenarios/gauntlet/tier1_dev.yaml").read_text())
    cand = initial_candidate()
    plan = bind_params(cand["red"], default_params(cand))
    cfg = build_scenario(suite, suite["blue_orders"][0], plan, seed=1)
    cfg.duration_s = 30.0
    aar = compile_aar(run_episode(cfg), cfg)
    assert {"loss_breakdown", "metrics"} <= set(aar)
    assert isinstance(score_from_metrics(aar["metrics"]), float)
    assert all("fate" in p for p in aar["platforms"]) if "platforms" in aar else True
