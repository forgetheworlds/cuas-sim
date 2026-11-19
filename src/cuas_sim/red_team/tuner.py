"""Optuna-TPE / CMA-ES tuner over candidate-declared continuous ranges (SPEC §6.4).

``eval_fn`` must already use Common Random Numbers (fixed seed grid) so trials differ only by params.
Trial 0 (Optuna) / the CMA mean (``x0``) is the untuned midpoint, so ``untuned_value`` is always logged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def tune_params(
    param_ranges: dict[str, tuple[float, float] | list[float]],
    eval_fn: Callable[[dict[str, float]], float],
    n_trials: int = 8,
    seed: int = 0,
    method: str = "optuna",
    x0: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Maximize ``eval_fn`` over ``param_ranges``. Returns best_params, best_value, untuned_value, trials."""
    if not param_ranges:
        val = float(eval_fn({}))
        return {
            "best_params": {},
            "best_value": val,
            "untuned_value": val,
            "method": "none",
            "trials": [{"params": {}, "value": val}],
        }
    x0 = x0 or {k: 0.5 * (float(lo) + float(hi)) for k, (lo, hi) in param_ranges.items()}
    if method == "cma":
        return _tune_cma(param_ranges, eval_fn, n_trials, seed, x0)
    return _tune_optuna(param_ranges, eval_fn, n_trials, seed, x0)


def _tune_optuna(param_ranges, eval_fn, n_trials, seed, x0):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, float(b[0]), float(b[1])) for k, b in param_ranges.items()}
        val = float(eval_fn(params))
        rows.append({"trial": trial.number, "params": dict(params), "value": val})
        return val

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=max(3, n_trials // 3))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({k: float(np.clip(x0[k], *map(float, param_ranges[k]))) for k in param_ranges})
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {
        "best_params": dict(study.best_params),
        "best_value": float(study.best_value),
        "untuned_value": rows[0]["value"],
        "method": "optuna-tpe",
        "trials": rows,
    }


def _tune_cma(param_ranges, eval_fn, n_trials, seed, x0):
    import cma

    keys = list(param_ranges)
    lo = np.array([float(param_ranges[k][0]) for k in keys])
    hi = np.array([float(param_ranges[k][1]) for k in keys])
    # Optimise in the unit cube so one sigma fits all parameters
    u0 = (np.array([x0[k] for k in keys]) - lo) / np.maximum(hi - lo, 1e-12)
    opts = cma.CMAOptions()
    opts.set(
        {
            "seed": seed + 1,
            "bounds": [[0.0] * len(keys), [1.0] * len(keys)],
            "verbose": -9,
            "maxfevals": n_trials,
        }
    )
    es = cma.CMAEvolutionStrategy(list(np.clip(u0, 0, 1)), 0.25, opts)
    rows: list[dict] = []

    def to_params(u):
        return {k: float(lo[i] + float(u[i]) * (hi[i] - lo[i])) for i, k in enumerate(keys)}

    v0 = float(eval_fn(to_params(u0)))
    rows.append({"trial": 0, "params": to_params(u0), "value": v0})
    while not es.stop() and len(rows) < n_trials:
        us = es.ask()
        vals = []
        for u in us:
            if len(rows) >= n_trials:
                vals.append(1e9)
                continue
            p = to_params(u)
            v = float(eval_fn(p))
            rows.append({"trial": len(rows), "params": p, "value": v})
            vals.append(-v)
        es.tell(us, vals)
    best = max(rows, key=lambda r: r["value"])
    return {
        "best_params": best["params"],
        "best_value": best["value"],
        "untuned_value": v0,
        "method": "cma-es",
        "trials": rows,
    }
