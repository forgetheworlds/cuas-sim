"""M1 contract: episode_moes keys present; hopkinson probit monotonic; loft bias upward."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.systems.endgame import hopkinson_cranz_damage, hopkinson_cranz_Z
from cuas_sim.systems.guidance import loft_bias

ROOT = Path(__file__).resolve().parents[2]


def test_hopkinson_probit_monotonic():
    zs = [hopkinson_cranz_Z(R, 8.0) for R in (0.5, 1, 2, 5, 10)]
    dmgs = [hopkinson_cranz_damage(z, soft=True, probit=True) for z in zs]
    assert all(dmgs[i] >= dmgs[i + 1] for i in range(len(dmgs) - 1))


def test_loft_bias_when_low():
    class T:
        def elevation(self, x, y):
            return 600.0

    a = loft_bias(np.array([0.0, 0.0, 620.0]), np.array([50.0, 0.0, -5.0]), T(), min_agl_m=80)
    assert a[2] > 0


def test_m0_scenario_still_runs_with_moes():
    cfg = load_scenario(ROOT / "scenarios" / "baseline_m0.yaml")
    cfg.duration_s = 3.0
    r = run_episode(cfg)
    for k in ("dal_value_destroyed", "leaker_rate", "cer", "cfit_rate", "red_alive"):
        assert k in r.metrics
