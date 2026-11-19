"""Contract: can_engage parity + NaN/Inf check + forced CFIT."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cuas_sim.core.engine import SimEngine, load_scenario
from cuas_sim.core.enums import WCS, Mode
from cuas_sim.systems.guidance import can_engage

ROOT = Path(__file__).resolve().parents[2]


def test_can_engage_parity_matrix():
    effector = {
        "alive": True,
        "ammo": 2,
        "cooldown_s": 0.0,
        "mode": Mode.CRUISE,
        "energy": 1.0,
        "pos": np.zeros(3),
    }
    track = {
        "confirmed": True,
        "authorized": True,
        "pos": np.array([1000.0, 0, 500.0]),
        "range_m": 1000.0,
        "closing": True,
    }
    order = {"wcs": WCS.WEAPONS_FREE, "min_range_m": 100.0, "max_range_m": 5000.0}
    assert can_engage(effector, track, order).ok
    assert not can_engage({**effector, "ammo": 0}, track, order).ok
    assert not can_engage(effector, track, {**order, "wcs": WCS.WEAPONS_HOLD}).ok
    assert not can_engage(effector, {**track, "confirmed": False}, order).ok
    assert not can_engage(effector, {**track, "authorized": False}, order).ok
    assert not can_engage(effector, {**track, "range_m": 50.0}, order).ok
    # Same call site used by fire control path: identical kwargs → identical GateResult
    g1 = can_engage(effector, track, order)
    g2 = can_engage(effector, track, order)
    assert g1 == g2


def test_no_nan_inf_after_short_run():
    cfg = load_scenario(ROOT / "scenarios" / "baseline_m0.yaml")
    cfg.duration_s = 4.0
    eng = SimEngine(cfg)
    eng.run()
    for name in eng.state.array_fields():
        arr = getattr(eng.state, name)
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), name


def test_forced_cfit():
    cfg = load_scenario(ROOT / "scenarios" / "baseline_m0.yaml")
    cfg.duration_s = 2.0
    eng = SimEngine(cfg)
    # Force red strike into the ground
    reds = [i for i, p in eng.policies.items()]
    assert reds
    rid = reds[0]
    eng.state.pos[rid, 2] = eng.terrain.elevation(eng.state.pos[rid, 0], eng.state.pos[rid, 1]) - 1.0
    eng.state.vel[rid] = 0.0
    # One physics step via platforms path
    from cuas_sim.platforms.intent import Intent

    events = []
    eng.fw_model.step(
        eng.state,
        np.array([rid]),
        [Intent()],
        eng.terrain,
        np.zeros((1, 3)),
        eng.cfg.dt,
        events,
    )
    assert eng.state.alive[rid] == False  # noqa: E712
    assert any(e["type"] == "CFIT" for e in events)
