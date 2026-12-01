"""Fair per-tactic Optuna CRN parameter tuner (SPEC §8.3)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna

from cuas_sim.command.schemas import Scenario
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.doe.sampler import ScenarioCompileCache, apply_tactic_to_scenario, compile_with_reuse
from cuas_sim.doe.schemas import DoeConfig, TacticSpec
from cuas_sim.io.metrics import compute_episode_metrics

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


@dataclass(frozen=True)
class TuningResult:
    """Result of fair per-tactic Optuna CRN optimization."""

    tactic_name: str
    policy: str
    n_trials: int
    n_seeds: int
    best_params: dict[str, float]
    best_objective: float
    best_metrics: dict[str, float] = field(default_factory=dict)
    default_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tactic_name": self.tactic_name,
            "policy": self.policy,
            "n_trials": int(self.n_trials),
            "n_seeds": int(self.n_seeds),
            "best_params": {k: float(v) for k, v in self.best_params.items()},
            "best_objective": float(self.best_objective),
            "best_metrics": {k: float(v) for k, v in self.best_metrics.items()},
            "default_metrics": {k: float(v) for k, v in self.default_metrics.items()},
        }


def _evaluate_tactic_crn(
    scenario: Scenario,
    seeds: list[int],
    objective_metric: str,
    compile_cache: ScenarioCompileCache,
    base_compiled: CompiledScenario | None,
    viewshed_res_m: float | None,
    traversability_res_m: float | None,
) -> tuple[float, dict[str, float]]:
    compiled = compile_with_reuse(
        scenario,
        cache=compile_cache,
        base_compiled=base_compiled,
        viewshed_res_m=viewshed_res_m,
        traversability_res_m=traversability_res_m,
    )
    engine = Engine(compiled, record_telemetry=False)
    ep_metrics = [
        compute_episode_metrics(scenario, engine.run_episode(master_seed=s)) for s in seeds
    ]
    mean_dal = float(np.mean([float(m["dal_value_destroyed"]) for m in ep_metrics]))
    mean_pen = float(np.mean([float(m["p_penetrate"]) for m in ep_metrics]))
    mean_cer = float(np.mean([float(m["cer"]) for m in ep_metrics]))
    mean_cfit = float(np.mean([float(m["cfit_rate"]) for m in ep_metrics]))

    if objective_metric == "p_penetrate":
        obj = mean_pen - 1e-3 * mean_cfit
    elif objective_metric == "cer_neg":
        obj = -mean_cer
    else:
        # Primary DAL destruction with gentle tie-breakers for zero-damage regimes
        obj = mean_dal + 0.02 * mean_pen - 0.005 * mean_cfit

    summary = {
        "dal_value_destroyed": mean_dal,
        "p_penetrate": mean_pen,
        "cer": mean_cer,
        "cfit_rate": mean_cfit,
    }
    return float(obj), summary


def tune_tactic_crn(
    base_scenario: Scenario,
    tactic: TacticSpec,
    *,
    n_trials: int,
    tuning_seeds: list[int],
    objective_metric: str = "dal_value_destroyed",
    sampler_seed: int = 42,
    base_compiled: CompiledScenario | None = None,
    viewshed_res_m: float | None = None,
    traversability_res_m: float | None = None,
) -> TuningResult:
    """Tune one Red tactic's continuous parameters fairly via Optuna TPE + CRN."""
    cache = ScenarioCompileCache()
    if base_compiled is not None:
        cache.seed_from(
            base_compiled,
            viewshed_res_m=viewshed_res_m,
            traversability_res_m=traversability_res_m,
        )

    default_scenario = apply_tactic_to_scenario(base_scenario, tactic, params=None)
    default_obj, default_summary = _evaluate_tactic_crn(
        default_scenario,
        tuning_seeds,
        objective_metric,
        cache,
        base_compiled,
        viewshed_res_m,
        traversability_res_m,
    )

    if not tactic.tunable_params or n_trials <= 0:
        return TuningResult(
            tactic_name=tactic.name,
            policy=tactic.policy,
            n_trials=0,
            n_seeds=len(tuning_seeds),
            best_params={},
            best_objective=default_obj,
            best_metrics=default_summary,
            default_metrics=default_summary,
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=int(sampler_seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    trial_metrics_by_number: dict[int, dict[str, float]] = {}

    def _objective(trial: optuna.Trial) -> float:
        params: dict[str, float] = {}
        for p in tactic.tunable_params:
            if p.step is not None:
                params[p.name] = float(
                    trial.suggest_float(p.name, float(p.low), float(p.high), step=float(p.step))
                )
            else:
                params[p.name] = float(trial.suggest_float(p.name, float(p.low), float(p.high)))
        cand_scenario = apply_tactic_to_scenario(base_scenario, tactic, params=params)
        obj, summary = _evaluate_tactic_crn(
            cand_scenario,
            tuning_seeds,
            objective_metric,
            cache,
            base_compiled,
            viewshed_res_m,
            traversability_res_m,
        )
        trial_metrics_by_number[trial.number] = summary
        return obj

    study.optimize(_objective, n_trials=int(n_trials), n_jobs=1)

    best_trial = study.best_trial
    best_params = {k: float(v) for k, v in best_trial.params.items()}
    best_obj = float(best_trial.value)
    best_summary = trial_metrics_by_number.get(best_trial.number, default_summary)

    # Keep default if tuning did not improve over default configuration
    if default_obj > best_obj:
        return TuningResult(
            tactic_name=tactic.name,
            policy=tactic.policy,
            n_trials=int(n_trials),
            n_seeds=len(tuning_seeds),
            best_params={},
            best_objective=default_obj,
            best_metrics=default_summary,
            default_metrics=default_summary,
        )

    return TuningResult(
        tactic_name=tactic.name,
        policy=tactic.policy,
        n_trials=int(n_trials),
        n_seeds=len(tuning_seeds),
        best_params=best_params,
        best_objective=best_obj,
        best_metrics=best_summary,
        default_metrics=default_summary,
    )


def _tune_worker(payload: tuple[Any, ...]) -> TuningResult:
    (
        base_scenario,
        tactic,
        n_trials,
        tuning_seeds,
        objective_metric,
        sampler_seed,
        base_compiled,
        viewshed_res_m,
        traversability_res_m,
    ) = payload
    return tune_tactic_crn(
        base_scenario,
        tactic,
        n_trials=n_trials,
        tuning_seeds=tuning_seeds,
        objective_metric=objective_metric,
        sampler_seed=sampler_seed,
        base_compiled=base_compiled,
        viewshed_res_m=viewshed_res_m,
        traversability_res_m=traversability_res_m,
    )


def tune_all_tactics(
    base_scenario: Scenario,
    config: DoeConfig,
    *,
    base_compiled: CompiledScenario | None = None,
    workers: int = 1,
) -> dict[str, TuningResult]:
    """Tune all competing Red tactics with equal Optuna CRN budgets."""
    tuning_seeds = [
        int(config.tuning_seed_start) + i for i in range(int(config.n_tuning_seeds))
    ]
    train_scenario = base_scenario.model_copy(deep=True)
    if config.tune_on_sampled_blue_order:
        from cuas_sim.command.blue_orders import (
            BlueOrderDistributionConfig,
            sample_blue_order_suite,
        )

        dist_cfg = (
            BlueOrderDistributionConfig.model_validate(config.blue_order_distribution)
            if config.blue_order_distribution
            else None
        )
        train_orders = sample_blue_order_suite(
            base_scenario.blue,
            n=1,
            seed=int(config.tuning_blue_order_seed),
            dist_cfg=dist_cfg,
        )
        if train_orders:
            train_scenario.blue = train_orders[0]

    n_trials = int(config.n_tuning_trials) if config.tuning_enabled else 0
    tasks = [
        (
            train_scenario,
            tactic,
            n_trials,
            tuning_seeds,
            config.objective_metric,
            int(config.epistemic_seed) + 1000 + idx,
            base_compiled if not config.tune_on_sampled_blue_order else None,
            config.viewshed_res_m,
            config.traversability_res_m,
        )
        for idx, tactic in enumerate(config.tactics)
    ]

    results: list[TuningResult]
    if workers > 1 and len(tasks) > 1 and config.tuning_enabled:
        max_w = min(int(workers), len(tasks))
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            results = list(pool.map(_tune_worker, tasks))
    else:
        results = [_tune_worker(t) for t in tasks]

    return {r.tactic_name: r for r in results}
