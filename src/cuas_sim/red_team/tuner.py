"""Optuna/CMA-ES CRN tuner over candidate-declared param ranges (SPEC §6.4)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def tune_params(
    param_ranges: dict[str, tuple[float, float] | list[float]],
    eval_fn: Callable[[dict[str, float]], float],
    n_trials: int = 8,
    seed: int = 0,
    method: str = "optuna",
) -> dict[str, Any]:
    """Maximize eval_fn over param_ranges. Returns best_params, best_value, trials."""
    if not param_ranges:
        val = float(eval_fn({}))
        return {"best_params": {}, "best_value": val, "trials": [{"params": {}, "value": val}]}

    if method == "cma":
        return _tune_cma(param_ranges, eval_fn, n_trials, seed)
    return _tune_optuna(param_ranges, eval_fn, n_trials, seed)


def _tune_optuna(param_ranges, eval_fn, n_trials, seed):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []

    def objective(trial: optuna.Trial) -> float:
        params = {}
        for k, bounds in param_ranges.items():
            lo, hi = float(bounds[0]), float(bounds[1])
            params[k] = trial.suggest_float(k, lo, hi)
        val = float(eval_fn(params))
        rows.append({"params": dict(params), "value": val})
        return val

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {"best_params": dict(study.best_params), "best_value": float(study.best_value), "trials": rows}


def _tune_cma(param_ranges, eval_fn, n_trials, seed):
    import cma

    keys = list(param_ranges.keys())
    x0 = []
    sigma0 = []
    bounds_lo = []
    bounds_hi = []
    for k in keys:
        lo, hi = float(param_ranges[k][0]), float(param_ranges[k][1])
        x0.append(0.5 * (lo + hi))
        sigma0.append(max(0.1 * (hi - lo), 1e-3))
        bounds_lo.append(lo)
        bounds_hi.append(hi)
    sigma = float(np.mean(sigma0))
    opts = cma.CMAOptions()
    opts.set("seed", seed)
    opts.set("bounds", [bounds_lo, bounds_hi])
    opts.set("verbose", -9)
    opts.set("maxfevals", n_trials)
    es = cma.CMAEvolutionStrategy(x0, sigma, opts)
    rows = []
    best_val = -1e18
    best_params = {k: x0[i] for i, k in enumerate(keys)}
    while not es.stop() and len(rows) < n_trials:
        xs = es.ask()
        vals = []
        for x in xs:
            params = {k: float(x[i]) for i, k in enumerate(keys)}
            v = float(eval_fn(params))
            vals.append(-v)  # CMA minimizes
            rows.append({"params": params, "value": v})
            if v > best_val:
                best_val = v
                best_params = params
        es.tell(xs, vals)
        if len(rows) >= n_trials:
            break
    return {"best_params": best_params, "best_value": float(best_val), "trials": rows[:n_trials]}
