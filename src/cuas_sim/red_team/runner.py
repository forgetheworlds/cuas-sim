"""Gauntlet runner: Dev tune → Held-Out eval → leaderboard promotion (SPEC §6.4)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cuas_sim.command.schemas import BlueDefenseOrder, ScenarioConfig
from cuas_sim.core.engine import run_episode
from cuas_sim.io.metrics import mean_ci, wilson_ci
from cuas_sim.red_team.aar import aggregate_aars, compile_aar, score_from_metrics
from cuas_sim.red_team.contract_gate import ContractViolation, run_contract_gate
from cuas_sim.red_team.tuner import tune_params

REPO = Path(__file__).resolve().parents[3]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load_suite(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_candidate(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _apply_params(red_plan: dict, params: dict) -> dict:
    """Merge tuned continuous params into platform policy_params / speeds."""
    out = json.loads(json.dumps(red_plan))  # deep copy
    for p in out.get("platforms", []):
        pp = dict(p.get("policy_params") or {})
        for k, v in params.items():
            if k == "speed":
                p["speed_mps"] = float(v)
            elif k in ("agl_m", "desired_alt_m", "cruise_alt"):
                if k == "agl_m" or k == "desired_alt_m":
                    p["desired_alt_m"] = float(v)
                pp[k] = float(v)
            else:
                pp[k] = float(v)
        p["policy_params"] = pp
    return out


def build_scenario(suite: dict, blue_order: dict, red_plan: dict, seed: int, record: bool = False) -> ScenarioConfig:
    blue = dict(blue_order)
    blue.pop("name", None)
    return ScenarioConfig.model_validate(
        {
            "name": f"{suite.get('suite', 'gauntlet')}_t{suite.get('tier', 0)}_{seed}",
            "duration_s": float(suite.get("duration_s", 100)),
            "dt": 0.02,
            "master_seed": int(seed),
            "terrain": suite.get("terrain") or {},
            "blue": blue,
            "red": red_plan,
            "wind_mean_mps": [2.0, 0.0],
            "wind_gust_sigma": 1.0,
            "record_telemetry": bool(record),
        }
    )


def evaluate_on_suite(
    suite: dict,
    red_plan: dict,
    seeds: list[int],
    record: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    aars = []
    scores = []
    leaks = []
    dals = []
    worst_blue = 1e9
    blue_orders = suite["blue_orders"]
    for bi, bo in enumerate(blue_orders):
        block = []
        for s in seeds:
            cfg = build_scenario(suite, bo, red_plan, seed=10_000 + bi * 100 + s, record=record and bi == 0 and s == seeds[0])
            result = run_episode(cfg)
            aar = compile_aar(result, cfg)
            aars.append(aar)
            sc = score_from_metrics(aar["metrics"])
            scores.append(sc)
            leaks.append(aar["metrics"]["leaker_rate"])
            dals.append(aar["metrics"]["dal_value_destroyed"])
            block.append(sc)
            if record and out_dir is not None and bi == 0 and s == seeds[0]:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "aar.json").write_text(json.dumps(aar, indent=2, default=float))
                (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2, default=float))
                if cfg.record_telemetry and hasattr(result, "telemetry"):
                    meta = {"scenario": cfg.name, "seed": cfg.master_seed, "git_sha": _git_sha()}
                    result.telemetry.flush(out_dir, meta, getattr(result, "terrain", None) and getattr(result.terrain, "heightmap", None))
        worst_blue = min(worst_blue, float(np.mean(block)))
    agg = aggregate_aars(aars)
    p, lo, hi = wilson_ci(int(round(sum(leaks))), len(leaks)) if leaks else (0, 0, 0)
    dm, dlo, dhi = mean_ci(np.array(dals, float)) if dals else (0, 0, 0)
    sm, slo, shi = mean_ci(np.array(scores, float)) if scores else (0, 0, 0)
    return {
        "aggregate": agg,
        "score": {"mean": sm, "ci95": [slo, shi]},
        "leaker": {"p": p, "ci95": [lo, hi]},
        "dal": {"mean": dm, "ci95": [dlo, dhi]},
        "worst_case_blue_score": worst_blue if worst_blue < 1e9 else None,
        "aars": aars,
    }


def tune_candidate_on_dev(
    candidate: dict,
    dev_suite: dict,
    n_trials: int = 8,
    n_seeds: int = 3,
    seed: int = 0,
    method: str = "optuna",
) -> dict[str, Any]:
    ranges = candidate.get("param_ranges") or {}
    red0 = candidate.get("red") or {k: candidate[k] for k in ("platforms", "budget", "emcon") if k in candidate}

    def eval_fn(params: dict) -> float:
        plan = _apply_params(red0, params)
        # CRN: fixed seed grid across blue orders
        seeds = list(range(n_seeds))
        ev = evaluate_on_suite(dev_suite, plan, seeds=seeds, record=False)
        return float(ev["score"]["mean"])

    tuned = tune_params(ranges, eval_fn, n_trials=n_trials, seed=seed, method=method)
    best_plan = _apply_params(red0, tuned["best_params"])
    return {"tuned": tuned, "best_plan": best_plan}


def promote(
    leaderboard_path: Path,
    *,
    generation: int,
    candidate_name: str,
    heldout_eval: dict,
    git_sha: str | None = None,
    replay_pointer: str | None = None,
    params: dict | None = None,
) -> dict:
    row = {
        "generation": generation,
        "candidate": candidate_name,
        "score_mean": heldout_eval["score"]["mean"],
        "score_ci95": heldout_eval["score"]["ci95"],
        "leaker_p": heldout_eval["leaker"]["p"],
        "leaker_ci95": heldout_eval["leaker"]["ci95"],
        "dal_mean": heldout_eval["dal"]["mean"],
        "dal_ci95": heldout_eval["dal"]["ci95"],
        "worst_case_blue_score": heldout_eval["worst_case_blue_score"],
        "loss_breakdown": heldout_eval["aggregate"].get("loss_breakdown"),
        "git_sha": git_sha or _git_sha(),
        "replay_pointer": replay_pointer,
        "params": params or {},
    }
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    with leaderboard_path.open("a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def run_generation(
    candidate_path: Path,
    out_dir: Path,
    *,
    generation: int,
    tier: int = 3,
    n_tune_trials: int = 6,
    n_dev_seeds: int = 2,
    n_heldout_seeds: int = 3,
    record_telemetry: bool = False,
    method: str = "optuna",
) -> dict:
    repo = REPO
    gate = run_contract_gate(repo, candidate_paths=[candidate_path])
    if not gate["ok"]:
        raise ContractViolation(gate["errors"])

    cand = load_candidate(candidate_path)
    dev = load_suite(repo / f"scenarios/gauntlet/tier{tier}_dev.yaml")
    held = load_suite(repo / f"scenarios/gauntlet/tier{tier}_heldout.yaml")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "contract_gate.json").write_text(json.dumps(gate, indent=2))

    tune_result = tune_candidate_on_dev(
        cand, dev, n_trials=n_tune_trials, n_seeds=n_dev_seeds, seed=100 + generation, method=method
    )
    (out_dir / "tune.json").write_text(json.dumps(tune_result["tuned"], indent=2, default=float))

    replay_dir = out_dir / "replay" if record_telemetry else None
    held_eval = evaluate_on_suite(
        held,
        tune_result["best_plan"],
        seeds=list(range(n_heldout_seeds)),
        record=record_telemetry,
        out_dir=replay_dir,
    )
    # Drop bulky per-episode aars from disk summary
    summary = {k: v for k, v in held_eval.items() if k != "aars"}
    summary["dev_best_value"] = tune_result["tuned"]["best_value"]
    summary["best_params"] = tune_result["tuned"]["best_params"]
    (out_dir / "heldout_eval.json").write_text(json.dumps(summary, indent=2, default=float))
    # Keep one aggregate AAR for the strategy agent
    (out_dir / "aar.json").write_text(json.dumps(held_eval["aggregate"], indent=2, default=float))

    row = promote(
        out_dir.parent / "leaderboard.jsonl",
        generation=generation,
        candidate_name=candidate_path.stem,
        heldout_eval=held_eval,
        replay_pointer=str(replay_dir) if replay_dir else None,
        params=tune_result["tuned"]["best_params"],
    )
    return {"gate": gate, "tune": tune_result["tuned"], "heldout": summary, "leaderboard_row": row, "best_plan": tune_result["best_plan"]}
