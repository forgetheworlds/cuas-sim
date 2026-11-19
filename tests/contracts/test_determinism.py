"""Contract: logical Parquet/telemetry hash identical across repeated runs with same master_seed."""

from __future__ import annotations

from pathlib import Path

from cuas_sim.core.engine import load_scenario, run_episode

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "scenarios" / "baseline_m0.yaml"


def test_logical_hash_deterministic():
    cfg = load_scenario(SCENARIO)
    cfg.duration_s = 8.0  # short but enough for radar scans + motion
    cfg.record_telemetry = True
    cfg.master_seed = 42
    h1 = run_episode(cfg).telemetry.logical_hash()
    h2 = run_episode(cfg).telemetry.logical_hash()
    assert h1 == h2
    assert len(h1) == 64
