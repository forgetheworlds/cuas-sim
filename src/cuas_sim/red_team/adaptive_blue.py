"""Adaptive Blue commander (SPEC §12 Milestone 4): Optuna search over BlueDefenseOrder + CommandByNegation
against a fixed Red plan (default: the M2 champion).

Search space (applied identically to every base order of a suite, i.e. a *doctrine* change, budget-neutral:
same
sites, same magazine):
  siting      radar / SHORAD / launcher displacement (dx, dy) within +/- 400-500 m, terrain-clamped, in-map
  WCS         WEAPONS_TIGHT | WEAPONS_FREE
  salvo       max_salvo in {1, 2, 3}
  EW          jammer beam bearing (CommandByNegation SHIFT_EW_SECTOR, effective at t=0)
  negation    ENGAGE_HOLD window (issue_t, duration; duration < 1 s => no order) and TOGGLE_RADAR_EMCON
  window,
              both subject to the 8 s human cognitive delay
Red sees the moved sites only through its usual noisy intel picture (runner.intel_picture).
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cuas_sim.command.schemas import NegationOrder
from cuas_sim.core.engine import run_episode
from cuas_sim.io.metrics import red_score
from cuas_sim.red_team.runner import build_scenario

MOVE = {"radar": 400.0, "shorad": 500.0, "launcher": 500.0}
COG_DELAY = 8.0


def sample_params(trial) -> dict:
    p = {}
    for role, m in MOVE.items():
        p[f"{role}_dx"] = trial.suggest_float(f"{role}_dx", -m, m)
        p[f"{role}_dy"] = trial.suggest_float(f"{role}_dy", -m, m)
    p["wcs"] = trial.suggest_categorical("wcs", [1, 2])
    p["max_salvo"] = trial.suggest_int("max_salvo", 1, 3)
    p["ew_bearing"] = trial.suggest_float("ew_bearing", np.pi / 2, 3 * np.pi / 2)
    p["hold_t"] = trial.suggest_float("hold_t", 0.0, 60.0)
    p["hold_dur"] = trial.suggest_float("hold_dur", 0.0, 20.0)
    p["emcon_t"] = trial.suggest_float("emcon_t", 0.0, 60.0)
    p["emcon_dur"] = trial.suggest_float("emcon_dur", 0.0, 15.0)
    return p


def baseline_params() -> dict | None:
    return None


def adapt_order(order: dict, p: dict | None, bounds=(8000.0, 5000.0)) -> tuple[dict, list]:
    """Return (modified order, negation orders) for one base order."""
    o = copy.deepcopy(order)
    if p is None:
        return o, []
    for s in o["sites"]:
        if s["role"] in MOVE:
            s["x"] = float(np.clip(float(s["x"]) + p[f"{s['role']}_dx"], 200.0, bounds[0] - 200.0))
            s["y"] = float(np.clip(float(s["y"]) + p[f"{s['role']}_dy"], 200.0, bounds[1] - 200.0))
            s.pop("z", None)
    o["wcs"] = int(p["wcs"])
    o["max_salvo"] = int(p["max_salvo"])
    neg = [
        NegationOrder(
            kind="SHIFT_EW_SECTOR",
            payload={"bearing_rad": float(p["ew_bearing"])},
            issue_t=-COG_DELAY,
            cognitive_delay_s=COG_DELAY,
        )
    ]
    if p["hold_dur"] >= 1.0:
        neg.append(
            NegationOrder(
                kind="ENGAGE_HOLD",
                payload={"duration_s": float(p["hold_dur"])},
                issue_t=float(p["hold_t"]),
                cognitive_delay_s=COG_DELAY,
            )
        )
    if p["emcon_dur"] >= 1.0:
        neg.append(
            NegationOrder(
                kind="TOGGLE_RADAR_EMCON",
                payload={"duration_s": float(p["emcon_dur"])},
                issue_t=float(p["emcon_t"]),
                cognitive_delay_s=COG_DELAY,
            )
        )
    return o, neg


def _episode(payload) -> dict:
    suite, oi, red_plan, seed, params = payload
    base = suite["blue_orders"][oi]
    terr = suite.get("terrain") or {}
    order, neg = adapt_order(
        base, params, (float(terr.get("size_x_m", 8000)), float(terr.get("size_y_m", 5000)))
    )
    cfg = build_scenario(suite, order, red_plan, seed)
    cfg.negation_orders = neg
    res = run_episode(cfg)
    m = dict(res.metrics)
    return {
        "order": base.get("name"),
        "seed": seed,
        "red_score": red_score(m),
        "dal": m["dal_value_destroyed"],
        "leak": m["strike_leak_frac"],
        "interceptors": m["interceptors_expended"],
        "shorad_fires": m["shorad_fires"],
        "killed_by_blue": m["loss_breakdown"]["SHORAD"] + m["loss_breakdown"]["INTERCEPTOR"],
    }


def evaluate(
    suite: dict, red_plan: dict, params: dict | None, seeds: list[int], pool: ProcessPoolExecutor
) -> list:
    payloads = [
        (suite, oi, red_plan, int(s) + 1000 * oi, params)
        for oi in range(len(suite["blue_orders"]))
        for s in seeds
    ]
    return list(pool.map(_episode, payloads))
