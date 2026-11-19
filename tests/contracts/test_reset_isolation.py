"""Contract: multi-episode reset() clears EKF contacts, cooldowns, nav drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cuas_sim.core.engine import SimEngine, load_scenario
from cuas_sim.core.enums import Mode

ROOT = Path(__file__).resolve().parents[2]


def test_reset_isolation():
    cfg = load_scenario(ROOT / "scenarios" / "baseline_m0.yaml")
    cfg.duration_s = 5.0
    cfg.record_telemetry = False
    eng = SimEngine(cfg)
    eng.run()
    # Dirty state expected
    assert eng.state.step_idx > 0
    eng.reset()
    assert eng.state.t == 0.0
    assert eng.state.step_idx == 0
    assert eng.tracker.bank.active.sum() == 0
    assert np.all(eng.state.cooldown_s == 0)
    assert np.all(eng.state.gnss_jammed == False)  # noqa: E712
    # Fresh magazine stowed
    for m in eng.magazine:
        assert eng.state.mode[m["slot"]] == Mode.STOWED
    # Run again — should not crash and should start clean
    r = eng.run()
    assert r.metrics["steps"] > 0
