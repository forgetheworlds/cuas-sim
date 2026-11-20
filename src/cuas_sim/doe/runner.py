"""Aleatory (CRN) + Epistemic (LHS/Sobol) DOE execution engine (SPEC §8.3)."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cuas_sim.command.blue_orders import BlueOrderDistributionConfig, sample_blue_order_suite
from cuas_sim.command.schemas import BlueDefenseOrder, Scenario
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.doe.sampler import (
    EpistemicSample,
    ScenarioCompileCache,
    apply_epistemic_sample,
    apply_tactic_to_scenario,
    compile_with_reuse,
    generate_epistemic_samples,
)
from cuas_sim.doe.schemas import DoeConfig, TacticSpec
from cuas_sim.doe.tuner import TuningResult, tune_all_tactics
from cuas_sim.io.metrics import (
    SCIENTIFIC_FRAMING,
    bootstrap_ci,
    compute_episode_metrics,
    mean_ci,
    paired_diff_ci,
    wilson_ci,
)

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


@dataclass
class DoeStudyResult:
    """Complete output payload from a DOE trade study."""

    config: DoeConfig
    config_path: str | None
    config_sha256: str
    base_scenario_sha256: str
    elapsed_s: float
    epistemic_samples: list[EpistemicSample]
    blue_orders_summary: list[dict[str, Any]]
    aleatory_seeds: list[int]
    tuning_results: dict[str, TuningResult]
    episodes: list[dict[str, Any]]
    tactic_summaries: dict[str, dict[str, Any]]
    paired_comparisons: list[dict[str, Any]]
    rank_robustness: list[dict[str, Any]]
    epistemic_breakdown: list[dict[str, Any]]
    compile_cache_stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_name": self.config.name,
            "description": self.config.description,
            "scientific_framing": SCIENTIFIC_FRAMING,
            "config_sha256": self.config_sha256,
            "base_scenario_sha256": self.base_scenario_sha256,
            "sampling_method": self.config.sampling_method,
            "n_epistemic": int(self.config.n_epistemic),
            "n_blue_orders": int(self.config.n_blue_orders),
            "n_aleatory_seeds": int(self.config.n_aleatory_seeds),
            "primary_moe": self.config.primary_moe,
            "elapsed_s": float(self.elapsed_s),
            "aleatory_seeds": list(self.aleatory_seeds),
            "epistemic_samples": [s.to_dict() for s in self.epistemic_samples],
            "blue_orders_summary": list(self.blue_orders_summary),
            "tuning_results": {k: v.to_dict() for k, v in self.tuning_results.items()},
            "tactic_summaries": self.tactic_summaries,
            "paired_comparisons": self.paired_comparisons,
            "rank_robustness": self.rank_robustness,
            "epistemic_breakdown": self.epistemic_breakdown,
            "compile_cache_stats": dict(self.compile_cache_stats),
            "n_total_episodes": len(self.episodes),
            "episodes": self.episodes,
        }


def _summarize_blue_order(idx: int, order: BlueDefenseOrder) -> dict[str, Any]:
    return {
        "blue_order_idx": int(idx),
        "wcs_interceptor": str(order.wcs_interceptor.value),
        "wcs_shorad": str(order.wcs_shorad.value),
        "shoot_look_shoot": bool(order.shoot_look_shoot),
        "salvo_cap": int(order.salvo_cap),
        "decoy_rcs_threshold_m2": float(order.decoy_rcs_threshold_m2),
        "ew_priority": str(order.ew_priority),
        "sites": [
            {
                "name": s.name,
                "role": s.role,
                "pos_xy_m": [float(s.pos_xy_m[0]), float(s.pos_xy_m[1])],
            }
            for s in order.sites
        ],
    }


def _run_cell_worker(payload: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    (
        ep_sample,
        blue_idx,
        blue_order,
        base_scenario,
        tactics,
        tuned_params_by_tactic,
        aleatory_seeds,
        base_rcs_mode,
        wind_dir_deg,
        ref_base_rcs,
        viewshed_res_m,
        traversability_res_m,
        base_compiled,
    ) = payload

    cache = ScenarioCompileCache()
    if base_compiled is not None:
        cache.seed_from(
            base_compiled,
            viewshed_res_m=viewshed_res_m,
            traversability_res_m=traversability_res_m,
        )

    sc_blue = base_scenario.model_copy(deep=True)
    sc_blue.blue = blue_order.model_copy(deep=True)

    cell_records: list[dict[str, Any]] = []
    for tactic_idx, tactic in enumerate(tactics):
        params = tuned_params_by_tactic.get(tactic.name)
        sc_tactic = apply_tactic_to_scenario(sc_blue, tactic, params=params)
        sc_ep = apply_epistemic_sample(
            sc_tactic,
            ep_sample,
            base_rcs_mode=base_rcs_mode,
            wind_dir_deg=wind_dir_deg,
            ref_base_rcs_m2=ref_base_rcs,
        )
        compiled = compile_with_reuse(
            sc_ep,
            cache=cache,
            viewshed_res_m=viewshed_res_m,
            traversability_res_m=traversability_res_m,
        )
        engine = Engine(compiled, record_telemetry=False)
        for seed in aleatory_seeds:
            res = engine.run_episode(master_seed=int(seed))
            moes = compute_episode_metrics(sc_ep, res)
            cell_records.append(
                {
                    "epistemic_idx": int(ep_sample.index),
                    "blue_order_idx": int(blue_idx),
                    "tactic_idx": int(tactic_idx),
                    "tactic_name": tactic.name,
                    "policy": tactic.policy,
                    "seed": int(seed),
                    "dal_value_destroyed": float(moes["dal_value_destroyed"]),
                    "p_penetrate": float(moes["p_penetrate"]),
                    "cer": float(moes["cer"]),
                    "cfit_rate": float(moes["cfit_rate"]),
                    "blue_loss_cost": float(moes["blue_loss_cost"]),
                    "blue_munitions_cost": float(moes["blue_munitions_cost"]),
                    "red_cost_committed": float(moes["red_cost_committed"]),
                    "interceptors_launched": int(moes["interceptors_launched"]),
                    "shorad_bursts": int(moes.get("shorad_bursts", 0)),
                    "red_killed_by_interceptor": int(moes.get("red_killed_by_interceptor", 0)),
                    "red_killed_by_shorad": int(moes.get("red_killed_by_shorad", 0)),
                    "red_cfit": int(moes.get("red_cfit", 0)),
                    "red_penetrated": int(moes.get("red_penetrated", 0)),
                    "n_red_strike": int(moes.get("n_red_strike", 0)),
                    "n_red_total": int(moes.get("n_red_total", 0)),
                    "any_penetration": bool(moes.get("any_penetration", False)),
                }
            )

    stats = {
        "compiles": cache.compiles,
        "terrain_hits": cache.terrain_hits,
        "viewshed_hits": cache.viewshed_hits,
    }
    return cell_records, stats


def _compute_tactic_summaries(
    tactics: list[TacticSpec],
    episodes: list[dict[str, Any]],
    n_blue_orders: int,
    primary_moe: str,
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for tactic in tactics:
        rows = [r for r in episodes if r["tactic_name"] == tactic.name]
        dal_vals = [float(r["dal_value_destroyed"]) for r in rows]
        pen_vals = [float(r["p_penetrate"]) for r in rows]
        cer_vals = [float(r["cer"]) for r in rows]
        cfit_vals = [float(r["cfit_rate"]) for r in rows]
        int_vals = [float(r["interceptors_launched"]) for r in rows]
        shorad_vals = [float(r["shorad_bursts"]) for r in rows]
        kill_int_vals = [float(r["red_killed_by_interceptor"]) for r in rows]
        kill_sh_vals = [float(r["red_killed_by_shorad"]) for r in rows]

        tot_strike = sum(int(r["n_red_strike"]) for r in rows)
        tot_pen = sum(int(r["red_penetrated"]) for r in rows)
        tot_red = sum(int(r["n_red_total"]) for r in rows)
        tot_cfit = sum(int(r["red_cfit"]) for r in rows)

        # Per-Blue-order breakdown and worst-case vs Blue Defense Order distribution
        by_blue: list[dict[str, Any]] = []
        for b_idx in range(n_blue_orders):
            b_rows = [r for r in rows if int(r["blue_order_idx"]) == b_idx]
            by_blue.append(
                {
                    "blue_order_idx": int(b_idx),
                    "n_episodes": len(b_rows),
                    "dal_value_destroyed": mean_ci(
                        [float(r["dal_value_destroyed"]) for r in b_rows]
                    ),
                    "p_penetrate": mean_ci([float(r["p_penetrate"]) for r in b_rows]),
                    "cer": mean_ci([float(r["cer"]) for r in b_rows]),
                    "cfit_rate": mean_ci([float(r["cfit_rate"]) for r in b_rows]),
                }
            )

        if primary_moe == "cfit_rate":
            worst_blue = max(by_blue, key=lambda b: float(b[primary_moe]["mean"]))
        else:
            worst_blue = min(by_blue, key=lambda b: float(b[primary_moe]["mean"]))

        summaries[tactic.name] = {
            "tactic_name": tactic.name,
            "policy": tactic.policy,
            "n_episodes": len(rows),
            "dal_value_destroyed": mean_ci(dal_vals),
            "dal_value_destroyed_bootstrap_95ci": list(bootstrap_ci(dal_vals, seed=42)),
            "p_penetrate_mean": mean_ci(pen_vals),
            "p_penetrate_wilson": wilson_ci(tot_pen, tot_strike),
            "cer": mean_ci(cer_vals),
            "cfit_rate_mean": mean_ci(cfit_vals),
            "cfit_rate_wilson": wilson_ci(tot_cfit, tot_red),
            "interceptors_launched": mean_ci(int_vals),
            "shorad_bursts": mean_ci(shorad_vals),
            "red_killed_by_interceptor": mean_ci(kill_int_vals),
            "red_killed_by_shorad": mean_ci(kill_sh_vals),
            "worst_case_blue_order": worst_blue,
            "by_blue_order": by_blue,
        }
    return summaries


def _compute_paired_comparisons(
    tactics: list[TacticSpec],
    episodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_tactic_key: dict[str, dict[tuple[int, int, int], dict[str, Any]]] = {}
    for tactic in tactics:
        by_tactic_key[tactic.name] = {
            (int(r["epistemic_idx"]), int(r["blue_order_idx"]), int(r["seed"])): r
            for r in episodes
            if r["tactic_name"] == tactic.name
        }

    comparisons: list[dict[str, Any]] = []
    for i in range(len(tactics)):
        for j in range(i + 1, len(tactics)):
            ta = tactics[i].name
            tb = tactics[j].name
            map_a = by_tactic_key[ta]
            map_b = by_tactic_key[tb]
            common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
            diffs: dict[str, dict[str, float]] = {}
            for moe in ("dal_value_destroyed", "p_penetrate", "cer", "cfit_rate"):
                vals_a = [float(map_a[k][moe]) for k in common_keys]
                vals_b = [float(map_b[k][moe]) for k in common_keys]
                mean_d, low_d, high_d = paired_diff_ci(vals_a, vals_b)
                diffs[moe] = {"mean_diff": mean_d, "low": low_d, "high": high_d}
            comparisons.append(
                {
                    "tactic_a": ta,
                    "tactic_b": tb,
                    "n_pairs": len(common_keys),
                    "diffs": diffs,
                }
            )
    return comparisons


def _compute_rank_robustness(
    tactics: list[TacticSpec],
    episodes: list[dict[str, Any]],
    n_epistemic: int,
    primary_moe: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n_t = len(tactics)
    rank_counts: dict[str, list[int]] = {t.name: [0] * n_t for t in tactics}
    rank_sums: dict[str, float] = {t.name: 0.0 for t in tactics}
    ep_breakdown: list[dict[str, Any]] = []

    for ep_idx in range(n_epistemic):
        ep_rows = [r for r in episodes if int(r["epistemic_idx"]) == ep_idx]
        scores_for_sort: list[tuple[tuple[float, float, float, int], str, dict[str, float]]] = []
        per_tactic_ep: dict[str, dict[str, float]] = {}

        for t_idx, tactic in enumerate(tactics):
            t_rows = [r for r in ep_rows if r["tactic_name"] == tactic.name]
            mean_dal = float(np.mean([float(r["dal_value_destroyed"]) for r in t_rows]))
            mean_pen = float(np.mean([float(r["p_penetrate"]) for r in t_rows]))
            mean_cer = float(np.mean([float(r["cer"]) for r in t_rows]))
            mean_cfit = float(np.mean([float(r["cfit_rate"]) for r in t_rows]))
            per_tactic_ep[tactic.name] = {
                "dal_value_destroyed": mean_dal,
                "p_penetrate": mean_pen,
                "cer": mean_cer,
                "cfit_rate": mean_cfit,
            }
            if primary_moe == "cfit_rate":
                sort_key = (mean_cfit, -mean_dal, -mean_pen, t_idx)
            elif primary_moe == "p_penetrate":
                sort_key = (-mean_pen, -mean_dal, mean_cfit, t_idx)
            elif primary_moe == "cer":
                sort_key = (-mean_cer, -mean_dal, mean_cfit, t_idx)
            else:
                sort_key = (-mean_dal, -mean_pen, mean_cfit, t_idx)
            scores_for_sort.append((sort_key, tactic.name, per_tactic_ep[tactic.name]))

        scores_for_sort.sort(key=lambda item: item[0])
        ranking = [item[1] for item in scores_for_sort]
        for rank_0, tname in enumerate(ranking):
            rank_counts[tname][rank_0] += 1
            rank_sums[tname] += float(rank_0 + 1)

        ep_breakdown.append(
            {
                "epistemic_idx": int(ep_idx),
                "ranking": ranking,
                "tactic_means": per_tactic_ep,
            }
        )

    robustness_rows: list[dict[str, Any]] = []
    denom = max(n_epistemic, 1)
    for tactic in tactics:
        counts = rank_counts[tactic.name]
        row: dict[str, Any] = {
            "tactic_name": tactic.name,
            "n_epistemic": int(n_epistemic),
            "mean_rank": float(rank_sums[tactic.name] / denom),
            "rank_counts": [int(c) for c in counts],
            "rank_fractions": [float(c / denom) for c in counts],
        }
        for r_idx, frac in enumerate(row["rank_fractions"], start=1):
            row[f"rank_{r_idx}_frac"] = frac
        robustness_rows.append(row)

    robustness_rows.sort(key=lambda r: float(r["mean_rank"]))
    return robustness_rows, ep_breakdown


def run_doe_study(
    config: DoeConfig | str | Path,
    *,
    workers: int = 1,
) -> DoeStudyResult:
    """Execute a complete Aleatory (CRN) + Epistemic (LHS/Sobol) DOE study."""
    t0 = time.perf_counter()
    config_path_str: str | None = None
    if isinstance(config, (str, Path)):
        config_path_str = str(config)
        cfg = DoeConfig.from_yaml(config)
    else:
        cfg = config

    base_path = cfg.resolve_base_scenario_path(config_path_str)
    base_scenario = Scenario.from_yaml(base_path)
    if cfg.t_max_override_s is not None:
        base_scenario.sim.t_max = float(cfg.t_max_override_s)
    base_scenario.sim.record_telemetry = False

    base_compiled = compile_scenario(
        base_scenario,
        viewshed_res_m=cfg.viewshed_res_m,
        traversability_res_m=cfg.traversability_res_m,
    )

    ref_base_rcs: float | None = None
    for grp in base_scenario.red.groups:
        if grp.role != "DECOY":
            ref_base_rcs = float(grp.base_rcs_m2)
            break

    # 1. Fair per-tactic Optuna CRN parameter tuning
    tuning_results = tune_all_tactics(
        base_scenario,
        cfg,
        base_compiled=base_compiled,
        workers=workers,
    )
    tuned_params_by_tactic = {
        name: res.best_params for name, res in tuning_results.items()
    }

    # 2. Epistemic samples & unseen BlueDefenseOrder suite
    epistemic_samples = generate_epistemic_samples(
        cfg.epistemic_factors,
        n_samples=int(cfg.n_epistemic),
        method=cfg.sampling_method,
        seed=int(cfg.epistemic_seed),
    )

    dist_cfg = (
        BlueOrderDistributionConfig.model_validate(cfg.blue_order_distribution)
        if cfg.blue_order_distribution
        else None
    )
    blue_orders = sample_blue_order_suite(
        base_scenario.blue,
        n=int(cfg.n_blue_orders),
        seed=int(cfg.blue_order_seed),
        dist_cfg=dist_cfg,
    )
    blue_orders_summary = [_summarize_blue_order(i, o) for i, o in enumerate(blue_orders)]
    aleatory_seeds = [int(cfg.aleatory_seed_start) + i for i in range(int(cfg.n_aleatory_seeds))]

    # 3. Evaluate (epistemic_idx, blue_order_idx) cells across all tactics & CRN seeds
    tasks: list[tuple[Any, ...]] = []
    for ep_sample in epistemic_samples:
        for blue_idx, blue_order in enumerate(blue_orders):
            # Only pass base_compiled when roughness matches base_scenario to avoid IPC overhead
            reuse_base = (
                base_compiled
                if abs(ep_sample.terrain_roughness_m - base_scenario.terrain.roughness_m) < 1e-9
                else None
            )
            tasks.append(
                (
                    ep_sample,
                    blue_idx,
                    blue_order,
                    base_scenario,
                    cfg.tactics,
                    tuned_params_by_tactic,
                    aleatory_seeds,
                    cfg.base_rcs_mode,
                    cfg.wind_dir_deg,
                    ref_base_rcs,
                    cfg.viewshed_res_m,
                    cfg.traversability_res_m,
                    reuse_base,
                )
            )

    episodes: list[dict[str, Any]] = []
    total_cache_stats = {"compiles": 0, "terrain_hits": 0, "viewshed_hits": 0}
    n_workers = max(1, int(workers))
    if n_workers > 1 and len(tasks) > 1:
        max_w = min(n_workers, len(tasks))
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            for cell_rows, cstats in pool.map(_run_cell_worker, tasks):
                episodes.extend(cell_rows)
                for k in total_cache_stats:
                    total_cache_stats[k] += int(cstats.get(k, 0))
    else:
        for task in tasks:
            cell_rows, cstats = _run_cell_worker(task)
            episodes.extend(cell_rows)
            for k in total_cache_stats:
                total_cache_stats[k] += int(cstats.get(k, 0))

    # 4. Aggregate MOEs, paired CRN comparisons, and rank-robustness across epistemic space
    tactic_summaries = _compute_tactic_summaries(
        cfg.tactics,
        episodes,
        n_blue_orders=len(blue_orders),
        primary_moe=cfg.primary_moe,
    )
    paired_comparisons = _compute_paired_comparisons(cfg.tactics, episodes)
    rank_robustness, epistemic_breakdown = _compute_rank_robustness(
        cfg.tactics,
        episodes,
        n_epistemic=len(epistemic_samples),
        primary_moe=cfg.primary_moe,
    )

    elapsed_s = time.perf_counter() - t0
    return DoeStudyResult(
        config=cfg,
        config_path=config_path_str,
        config_sha256=cfg.sha256(),
        base_scenario_sha256=base_scenario.sha256(),
        elapsed_s=elapsed_s,
        epistemic_samples=epistemic_samples,
        blue_orders_summary=blue_orders_summary,
        aleatory_seeds=aleatory_seeds,
        tuning_results=tuning_results,
        episodes=episodes,
        tactic_summaries=tactic_summaries,
        paired_comparisons=paired_comparisons,
        rank_robustness=rank_robustness,
        epistemic_breakdown=epistemic_breakdown,
        compile_cache_stats=total_cache_stats,
    )
