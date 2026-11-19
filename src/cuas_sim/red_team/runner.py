"""Gauntlet runner: contract gate → Dev tune (CRN) → Dev AAR → sealed Held-Out eval → leaderboard (SPEC §6.4).

Information flow (anti-overfitting): the strategy agent only ever sees the *Dev* suite AAR and the scalar
Held-Out promotion result.  Held-Out seeds are drawn from a sealed base defined here (never in YAML) and
Held-Out AARs are written to disk for humans but never returned to the agent API.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cuas_sim.command.schemas import ScenarioConfig
from cuas_sim.core.engine import run_episode
from cuas_sim.io.metrics import mean_ci, wilson_ci
from cuas_sim.red_team.aar import aggregate_aars, compile_aar
from cuas_sim.red_team.contract_gate import ContractViolation, run_contract_gate
from cuas_sim.red_team.tuner import tune_params

REPO = Path(__file__).resolve().parents[3]
GAUNTLET = REPO / "scenarios/gauntlet"
DEV_TUNE_SEED_BASE = 1_000
DEV_EVAL_SEED_BASE = 20_000
_HELDOUT_SEED_BASE = 9_100_000  # sealed: not in any YAML, never exposed to the strategy agent
SITE_KEYS = {
    "radar": "radar",
    "launcher": "launcher",
    "bunker": "defended_asset",
    "defended_asset": "defended_asset",
    "shorad": "shorad",
    "jammer": "jammer",
    "esm": "esm",
    "eo_ir": "eo_ir",
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def verify_manifest() -> None:
    """Refuse to run if any read-only gauntlet YAML differs from MANIFEST.sha256."""
    for line in (GAUNTLET / "MANIFEST.sha256").read_text().split("\n"):
        if not line.strip():
            continue
        digest, name = line.split()
        got = hashlib.sha256((GAUNTLET / name).read_bytes()).hexdigest()
        if got != digest:
            raise ContractViolation([f"gauntlet suite {name} modified (sha256 mismatch)"])


def load_suite(tier: int, kind: str) -> dict:
    verify_manifest()
    return yaml.safe_load((GAUNTLET / f"tier{tier}_{kind}.yaml").read_text())


def load_candidate(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


_PH = re.compile(r"^(-?)\$([A-Za-z_][A-Za-z0-9_]*)(?:\*(-?[0-9.]+))?$")


def bind_params(obj: Any, params: dict) -> Any:
    """Replace ``"$name"``, ``"-$name"`` or ``"$name*k"`` placeholders with tuned values (recursively)."""
    if isinstance(obj, dict):
        return {k: bind_params(v, params) for k, v in obj.items()}
    if isinstance(obj, list):
        return [bind_params(v, params) for v in obj]
    if isinstance(obj, str):
        m = _PH.match(obj.strip())
        if m:
            sign, name, k = m.groups()
            if name not in params:
                raise KeyError(f"unbound tunable parameter ${name}")
            v = float(params[name]) * (float(k) if k else 1.0)
            return -v if sign else v
    return obj


def default_params(candidate: dict) -> dict:
    return {k: 0.5 * (float(lo) + float(hi)) for k, (lo, hi) in (candidate.get("param_ranges") or {}).items()}


def intel_picture(order: dict, sigma: float, seed: int) -> dict[str, list[float]]:
    """Noisy pre-mission intel on every Blue site role (per-axis Gaussian sigma; bunker is surveyed
    exactly)."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 4242])))
    out = {}
    for s in order["sites"]:
        dx, dy = rng.normal(0.0, sigma, 2)
        if s["role"] == "defended_asset":
            dx = dy = 0.0
        out.setdefault(s["role"], [float(s["x"]) + float(dx), float(s["y"]) + float(dy)])
    return out


def resolve_plan(red_plan: dict, order: dict, sigma: float, seed: int) -> dict:
    """Turn a candidate plan (``target: radar`` etc.) into a concrete RedStrikePlan for one episode."""
    intel = intel_picture(order, sigma, seed)
    plan = json.loads(json.dumps(red_plan))
    for p in plan.get("platforms", []):
        pp = dict(p.get("policy_params") or {})
        tgt = p.pop("target", None)
        if tgt is not None:
            role = SITE_KEYS[str(tgt)]
            if role not in intel:  # site absent in this tier → fall back to radar
                role = "radar"
            pp["target_xy"] = intel[role]
        pp.setdefault("start_xy", [float(p["x"]), float(p["y"])])
        p["policy_params"] = pp
    return plan


def build_scenario(
    suite: dict, order: dict, red_plan: dict, seed: int, record: bool = False
) -> ScenarioConfig:
    blue = {k: v for k, v in order.items() if k not in ("name", "epistemic")}
    sigma = float(suite.get("intel_sigma_m", 150.0))
    extra = (
        {"installation": suite["installation"]} if suite.get("installation") is not None else {}
    )  # M5 variants
    return ScenarioConfig.model_validate(
        {
            **extra,
            "name": f"t{suite.get('tier', 0)}_{suite.get('suite', 'x')}_{order.get('name', 'o')}_{seed}",
            "duration_s": float(suite.get("duration_s", 120)),
            "dt": 0.02,
            "master_seed": int(seed),
            "terrain": suite.get("terrain") or {},
            "blue": blue,
            "red": resolve_plan(red_plan, order, sigma, seed),
            "wind_mean_mps": [2.0, 0.0],
            "wind_gust_sigma": 1.0,
            "epistemic": dict(order.get("epistemic") or {}),
            "record_telemetry": bool(record),
        }
    )


def _episode(payload: tuple) -> dict:
    suite, oi, red_plan, seed, record_dir = payload
    order = suite["blue_orders"][oi]
    cfg = build_scenario(suite, order, red_plan, seed, record=record_dir is not None)
    res = run_episode(cfg)
    aar = compile_aar(res, cfg)
    aar["blue_order"] = order.get("name", str(oi))
    if record_dir is not None:
        out = Path(record_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "scenario": cfg.name,
            "seed": cfg.master_seed,
            "git_sha": _git_sha(),
            "blue_order": order.get("name"),
            "tier": suite.get("tier"),
            "suite": suite.get("suite"),
            "metrics": aar["metrics"],
            "red_plan": cfg.red.model_dump(),
            "validity_envelope": "io.metrics.VALIDITY_ENVELOPE",
        }
        res.telemetry.flush(out, meta, heightmap=res.terrain.z)
        (out / "aar.json").write_text(json.dumps(aar, indent=2, default=float))
        (out / "events.jsonl").write_text("\n".join(json.dumps(e, default=float) for e in res.events) + "\n")
    return aar


def evaluate_on_suite(
    suite: dict,
    red_plan: dict,
    seeds: list[int],
    pool: ProcessPoolExecutor | None = None,
    keep_aars: bool = True,
) -> dict[str, Any]:
    payloads = [
        (suite, oi, red_plan, int(s) + 1000 * oi, None)
        for oi in range(len(suite["blue_orders"]))
        for s in seeds
    ]
    aars = list(pool.map(_episode, payloads)) if pool is not None else [_episode(p) for p in payloads]
    scores = np.array([a["metrics"]["red_score"] for a in aars])
    dals = np.array([a["metrics"]["dal_value_destroyed"] for a in aars])
    leaks = np.array([a["metrics"]["leaker_rate"] for a in aars])
    per_order = {}
    for a in aars:
        per_order.setdefault(a["blue_order"], []).append(a["metrics"]["red_score"])
    per_order_mean = {k: float(np.mean(v)) for k, v in per_order.items()}
    worst = min(per_order_mean, key=per_order_mean.get)
    sm, slo, shi = mean_ci(scores)
    dm, dlo, dhi = mean_ci(dals)
    p, lo, hi = wilson_ci(int(leaks.sum()), len(leaks))
    out = {
        "n": len(aars),
        "score": {"mean": sm, "ci95": [slo, shi]},
        "dal": {"mean": dm, "ci95": [dlo, dhi]},
        "leaker": {"p": p, "ci95": [lo, hi]},
        "per_blue_order_score": per_order_mean,
        "worst_case_blue_order": worst,
        "worst_case_blue_score": per_order_mean[worst],
        "aggregate": aggregate_aars(aars),
    }
    if keep_aars:
        out["aars"] = aars
    return out


def tune_candidate_on_dev(
    candidate: dict,
    dev_suite: dict,
    n_trials: int = 10,
    n_seeds: int = 3,
    seed: int = 0,
    method: str = "optuna",
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """CRN tuning: every trial is scored on the identical Dev (order, seed) grid."""
    ranges = candidate.get("param_ranges") or {}
    red0 = candidate["red"]
    seeds = [DEV_TUNE_SEED_BASE + s for s in range(n_seeds)]

    def eval_fn(params: dict) -> float:
        ev = evaluate_on_suite(dev_suite, bind_params(red0, params), seeds, pool=pool, keep_aars=False)
        return float(ev["score"]["mean"])

    tuned = tune_params(
        ranges, eval_fn, n_trials=n_trials, seed=seed, method=method, x0=default_params(candidate)
    )
    return {"tuned": tuned, "best_plan": bind_params(red0, tuned["best_params"])}


def promote(leaderboard_path: Path, row: dict) -> dict:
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
    n_tune_trials: int = 10,
    n_dev_seeds: int = 3,
    n_dev_eval_seeds: int = 6,
    n_heldout_seeds: int = 12,
    method: str = "optuna",
    pool: ProcessPoolExecutor | None = None,
    champion_score: float | None = None,
) -> dict:
    """One generation. Returns the *agent-visible* view (dev AAR + scalar held-out result) and full record."""
    gate = run_contract_gate(REPO, candidate_paths=[candidate_path], tier=tier)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "contract_gate.json").write_text(json.dumps(gate, indent=2))
    if not gate["ok"]:
        raise ContractViolation(gate["errors"])
    cand = load_candidate(candidate_path)
    dev = load_suite(tier, "dev")
    held = load_suite(tier, "heldout")

    tr = tune_candidate_on_dev(
        cand,
        dev,
        n_trials=n_tune_trials,
        n_seeds=n_dev_seeds,
        seed=100 + generation,
        method=method,
        pool=pool,
    )
    (out_dir / "tune.json").write_text(json.dumps(tr["tuned"], indent=2, default=float))
    plan = tr["best_plan"]

    dev_eval = evaluate_on_suite(
        dev, plan, [DEV_EVAL_SEED_BASE + s for s in range(n_dev_eval_seeds)], pool=pool
    )
    (out_dir / "aar.json").write_text(
        json.dumps(dev_eval["aggregate"], indent=2, default=float)
    )  # agent-visible

    held_eval = evaluate_on_suite(
        held, plan, [_HELDOUT_SEED_BASE + s for s in range(n_heldout_seeds)], pool=pool
    )
    sealed = out_dir / "sealed_heldout"
    sealed.mkdir(exist_ok=True)
    (sealed / "heldout_eval.json").write_text(
        json.dumps({k: v for k, v in held_eval.items() if k != "aars"}, indent=2, default=float)
    )
    (sealed / "heldout_aars.jsonl").write_text(
        "\n".join(json.dumps(a, default=float) for a in held_eval["aars"]) + "\n"
    )

    hs = float(held_eval["score"]["mean"])
    promoted = champion_score is None or hs > champion_score
    row = {
        "generation": generation,
        "candidate": cand.get("name", candidate_path.stem),
        "candidate_path": str(candidate_path.relative_to(REPO)),
        "tier": tier,
        "suite": "heldout",
        "score_mean": hs,
        "score_ci95": held_eval["score"]["ci95"],
        "dal_mean": held_eval["dal"]["mean"],
        "dal_ci95": held_eval["dal"]["ci95"],
        "leaker_p": held_eval["leaker"]["p"],
        "leaker_ci95": held_eval["leaker"]["ci95"],
        "worst_case_blue_order": held_eval["worst_case_blue_order"],
        "worst_case_blue_score": held_eval["worst_case_blue_score"],
        "dev_score_mean": dev_eval["score"]["mean"],
        "dev_tune_best": tr["tuned"]["best_value"],
        "n_heldout_episodes": held_eval["n"],
        "loss_frac": held_eval["aggregate"].get("loss_frac"),
        "promoted": promoted,
        "git_sha": _git_sha(),
        "replay_pointer": None,
        "params": tr["tuned"]["best_params"],
        "red_cost": sum(float(p["unit_cost"]) for p in plan["platforms"]),
    }
    return {
        "row": row,
        "plan": plan,
        "dev_aar": dev_eval["aggregate"],
        "heldout_score": hs,
        "promoted": promoted,
        "gate": gate,
    }


def record_replay(tier: int, plan: dict, out_dir: Path, order_index: int = 0, seed_offset: int = 0) -> Path:
    """Record full 50 Hz telemetry for one sealed Held-Out Boss episode (M3 viewer input)."""
    held = load_suite(tier, "heldout")
    _episode((held, order_index, plan, _HELDOUT_SEED_BASE + 777 + seed_offset, str(out_dir)))
    return Path(out_dir)
