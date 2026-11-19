"""Aleatory + Epistemic DOE, Optuna fair tuning, CRN paired CIs (SPEC §8.3)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from cuas_sim.command.schemas import BlueDefenseOrder, ScenarioConfig, SiteSpec
from cuas_sim.core.engine import run_episode
from cuas_sim.io.metrics import VALIDITY_ENVELOPE, mean_ci, paired_diff_ci, print_validity_envelope, wilson_ci


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def latin_hypercube(n: int, bounds: dict[str, tuple[float, float]], seed: int) -> list[dict]:
    """Simple LHS over named bounds."""
    rng = np.random.Generator(np.random.PCG64(seed))
    keys = list(bounds.keys())
    d = len(keys)
    u = np.zeros((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.random(n)) / n
    out = []
    for i in range(n):
        row = {}
        for j, k in enumerate(keys):
            lo, hi = bounds[k]
            row[k] = float(lo + u[i, j] * (hi - lo))
        out.append(row)
    return out


def sample_blue_orders(n: int, seed: int, base: BlueDefenseOrder | None = None) -> list[BlueDefenseOrder]:
    """Distribution of BlueDefenseOrders: siting jitter, WCS, salvo."""
    rng = np.random.Generator(np.random.PCG64(seed))
    orders = []
    for i in range(n):
        sites = [
            SiteSpec(name="radar_ridge", x=4200 + rng.normal(0, 80), y=2500 + rng.normal(0, 60),
                     mast_height_m=12, role="radar", unit_cost=250000, vulnerability="soft"),
            SiteSpec(name="launcher_1", x=4500 + rng.normal(0, 60), y=2300 + rng.normal(0, 60),
                     role="launcher", unit_cost=180000, vulnerability="soft"),
            SiteSpec(name="shorad_valley", x=3800 + rng.normal(0, 100), y=2500 + rng.normal(0, 80),
                     mast_height_m=3, role="shorad", unit_cost=320000, vulnerability="soft"),
            SiteSpec(name="jammer", x=4000 + rng.normal(0, 50), y=2700 + rng.normal(0, 50),
                     role="jammer", unit_cost=120000, vulnerability="soft"),
            SiteSpec(name="esm", x=4400 + rng.normal(0, 50), y=2600 + rng.normal(0, 40),
                     role="esm", unit_cost=90000, vulnerability="soft"),
            SiteSpec(name="eo_ir", x=4800 + rng.normal(0, 40), y=2500 + rng.normal(0, 40),
                     mast_height_m=6, role="eo_ir", unit_cost=70000, vulnerability="soft"),
            SiteSpec(name="dal_bunker", x=5200, y=2500, role="defended_asset",
                     bounding_radius_m=4, unit_cost=500000, vulnerability="hardened"),
        ]
        wcs = int(rng.choice([1, 2]))  # TIGHT or FREE
        salvo = int(rng.choice([1, 2]))
        orders.append(BlueDefenseOrder(sites=sites, wcs=wcs, max_salvo=salvo, interceptor_rails=2,
                                       min_engage_range_m=300, max_engage_range_m=7000, N_prime=4.0,
                                       seeker_range_m=900))
    return orders


def make_red_tactic_cfg(tactic: str, params: dict, blue: BlueDefenseOrder, seed: int, duration_s: float = 85.0) -> ScenarioConfig:
    """Build a ScenarioConfig for High-Dive / NOE / Bait+Split."""
    target = [5200.0, 2500.0]
    terrain = dict(size_x_m=8000, size_y_m=5000, res_m=80, base_elev_m=600, ridge_x_m=4000,
                   ridge_height_m=400, ridge_width_m=700, valley_width_m=450, flank_slope=0.05,
                   roughness_m=20.0, terrain_seed=7)
    platforms = []
    if tactic == "high_dive":
        platforms.append({
            "name": "hd_strike", "platform": "AIR_FIXED_WING", "x": 2400, "y": 2500, "z": 1200,
            "heading_rad": 0.0, "speed_mps": float(params.get("speed", 40)), "role": "strike",
            "base_rcs_m2": 0.05, "warhead_mass_kg": 8, "bounding_radius_m": 0.9, "unit_cost": 18000,
            "alt_mode": "ASL", "desired_alt_m": float(params.get("cruise_alt", 1200)),
            "policy": "high_dive",
            "policy_params": {"target_xy": target, "dive_pitch_rad": float(params.get("dive_pitch_rad", 0.45)),
                              "cruise_alt": float(params.get("cruise_alt", 1200)), "start_xy": [2400, 2500]},
        })
    elif tactic == "noe":
        platforms.append({
            "name": "noe_strike", "platform": "AIR_FIXED_WING", "x": 2400, "y": 2500, "z": 700,
            "heading_rad": 0.0, "speed_mps": float(params.get("speed", 32)), "role": "strike",
            "base_rcs_m2": 0.04, "warhead_mass_kg": 8, "bounding_radius_m": 0.9, "unit_cost": 18000,
            "alt_mode": "AGL", "desired_alt_m": float(params.get("agl_m", 60)),
            "policy": "noe",
            "policy_params": {"target_xy": target, "agl_m": float(params.get("agl_m", 60)),
                              "y_offset": float(params.get("y_offset", 0.0)), "start_xy": [2400, 2500]},
            "emit_rf": False,
        })
    elif tactic == "bait_split":
        platforms.append({
            "name": "bait", "platform": "AIR_FIXED_WING", "x": 2200, "y": 2900, "z": 1100,
            "heading_rad": 0.0, "speed_mps": 28, "role": "decoy",
            "base_rcs_m2": 0.35, "warhead_mass_kg": 0.5, "bounding_radius_m": 0.8, "unit_cost": 3000,
            "desired_alt_m": 1100, "policy": "bait", "emit_rf": True,
            "policy_params": {"target_xy": target, "y_offset": 400, "start_xy": [2200, 2900]},
        })
        platforms.append({
            "name": "split_strike", "platform": "AIR_QUADCOPTER", "x": 2300, "y": 2200, "z": 720,
            "heading_rad": 0.0, "speed_mps": float(params.get("speed", 18)), "role": "strike",
            "base_rcs_m2": 0.03, "micro_doppler_rcs": 0.025, "warhead_mass_kg": 2.0,
            "bounding_radius_m": 0.5, "unit_cost": 8000, "alt_mode": "AGL",
            "desired_alt_m": float(params.get("agl_m", 70)),
            "policy": "bait_split_strike",
            "policy_params": {"target_xy": target, "delay_s": float(params.get("delay_s", 12.0)),
                              "agl_m": float(params.get("agl_m", 70)), "y_offset": -250,
                              "start_xy": [2300, 2200]},
        })
    else:
        raise ValueError(tactic)
    return ScenarioConfig.model_validate({
        "name": f"m1_{tactic}",
        "duration_s": duration_s,
        "dt": 0.02,
        "master_seed": seed,
        "terrain": terrain,
        "blue": blue.model_dump(),
        "red": {"platforms": platforms, "budget": 50000, "emcon": "silent"},
        "wind_mean_mps": [2.0, 0.0],
        "wind_gust_sigma": 1.0,
        "record_telemetry": False,
    })


def _eval_one(payload: tuple) -> dict:
    tactic, params, blue_dict, seed, duration, epi = payload
    blue = BlueDefenseOrder.model_validate(blue_dict)
    cfg = make_red_tactic_cfg(tactic, params, blue, seed, duration)
    if epi:
        cfg.epistemic = epi
    r = run_episode(cfg)
    return {"seed": seed, "tactic": tactic, "metrics": r.metrics, "params": params, "epi": epi}


def tune_tactic(tactic: str, blue_orders: list[BlueDefenseOrder], n_trials: int = 12, seed: int = 0,
                duration_s: float = 60.0, n_eval_seeds: int = 8) -> dict:
    """Optuna fair tuning of continuous params (CRN across tactics via shared seeds)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        if tactic == "high_dive":
            params = {
                "dive_pitch_rad": trial.suggest_float("dive_pitch_rad", 0.2, 0.7),
                "cruise_alt": trial.suggest_float("cruise_alt", 900, 1400),
                "speed": trial.suggest_float("speed", 34, 48),
            }
        elif tactic == "noe":
            params = {
                "agl_m": trial.suggest_float("agl_m", 40, 100),
                "y_offset": trial.suggest_float("y_offset", -200, 200),
                "speed": trial.suggest_float("speed", 26, 40),
            }
        else:
            params = {
                "delay_s": trial.suggest_float("delay_s", 5, 25),
                "agl_m": trial.suggest_float("agl_m", 40, 100),
                "speed": trial.suggest_float("speed", 14, 22),
            }
        # Mean leaker across first blue order + CRN seeds (maximize penetration)
        scores = []
        for s in range(n_eval_seeds):
            cfg = make_red_tactic_cfg(tactic, params, blue_orders[0], seed=1000 + s, duration_s=duration_s)
            m = run_episode(cfg).metrics
            scores.append(m["leaker_rate"] + 0.5 * m["dal_value_destroyed"] - 0.2 * m["cfit_rate"])
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {"best_params": study.best_params, "best_value": study.best_value, "n_trials": n_trials}


def run_doe(
    out_dir: Path,
    n_aleatory: int = 40,
    n_blue: int = 5,
    n_epistemic: int = 8,
    n_tune_trials: int = 10,
    duration_s: float = 70.0,
    workers: int = 8,
    seed: int = 42,
) -> dict:
    """Full M1 gate DOE: tune tactics, aleatory CRN sweep × Blue orders, epistemic LHS wrap."""
    print_validity_envelope()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blue_orders = sample_blue_orders(n_blue, seed=seed)
    tactics = ["high_dive", "noe", "bait_split"]

    print(f"\n=== Fair Optuna tuning ({n_tune_trials} trials each, duration={duration_s}s) ===")
    tuned = {}
    for tac in tactics:
        print(f"  tuning {tac}...")
        tuned[tac] = tune_tactic(tac, blue_orders, n_trials=n_tune_trials, seed=seed + hash(tac) % 1000,
                                 duration_s=duration_s, n_eval_seeds=6)
        print(f"    best={tuned[tac]['best_value']:.3f} params={tuned[tac]['best_params']}")

    # Aleatory layer: CRN seeds × blue orders
    print(f"\n=== Aleatory CRN sweep: {n_aleatory} seeds × {n_blue} Blue orders ===")
    payloads = []
    for bi, blue in enumerate(blue_orders):
        for s in range(n_aleatory):
            for tac in tactics:
                payloads.append((tac, tuned[tac]["best_params"], blue.model_dump(), 10_000 + bi * 1000 + s,
                                 duration_s, {}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        aleatory = list(pool.map(_eval_one, payloads, chunksize=max(1, len(payloads) // (workers * 4))))

    # Summaries per tactic
    summary = {}
    for tac in tactics:
        rows = [r for r in aleatory if r["tactic"] == tac]
        leak = np.array([r["metrics"]["leaker_rate"] for r in rows])
        dal = np.array([r["metrics"]["dal_value_destroyed"] for r in rows])
        cer = np.array([r["metrics"]["cer"] for r in rows])
        cfit = np.array([r["metrics"]["cfit_rate"] for r in rows])
        # worst-case blue order (mean leaker per blue block)
        worst = 1e9
        for bi in range(n_blue):
            block = [r for r in rows if (r["seed"] - 10_000) // 1000 == bi]
            if block:
                worst = min(worst, float(np.mean([r["metrics"]["leaker_rate"] for r in block])))
        p, lo, hi = wilson_ci(int(leak.sum()), len(leak))
        dm, dlo, dhi = mean_ci(dal)
        summary[tac] = {
            "n": len(rows),
            "leaker_rate": {"p": p, "ci95": [lo, hi]},
            "dal_destroyed": {"mean": dm, "ci95": [dlo, dhi]},
            "cer_mean": float(cer.mean()),
            "cfit_rate_mean": float(cfit.mean()),
            "worst_blue_leaker_mean": worst if worst < 1e9 else None,
            "params": tuned[tac]["best_params"],
        }

    # Paired CRN diffs vs high_dive
    paired = {}
    base = [r for r in aleatory if r["tactic"] == "high_dive"]
    base_by_seed = {r["seed"]: r["metrics"]["leaker_rate"] for r in base}
    for tac in ("noe", "bait_split"):
        a, b = [], []
        for r in aleatory:
            if r["tactic"] != tac:
                continue
            if r["seed"] in base_by_seed:
                a.append(r["metrics"]["leaker_rate"])
                b.append(base_by_seed[r["seed"]])
        paired[f"{tac}_minus_high_dive"] = {
            "mean_diff": paired_diff_ci(np.array(a), np.array(b))[0],
            "ci95": list(paired_diff_ci(np.array(a), np.array(b))[1:]),
        }

    # Epistemic LHS
    print(f"\n=== Epistemic LHS: {n_epistemic} samples ===")
    bounds = {
        "clutter_agl_m": (40.0, 120.0),
        "notch_mps": (1.5, 5.0),
        "base_rcs_m2": (0.02, 0.08),
        "c2_latency_mu": (0.0, 1.2),  # log-mu
        "terrain_roughness_m": (5.0, 40.0),
        "wind_mps": (0.0, 8.0),
    }
    lhs = latin_hypercube(n_epistemic, bounds, seed=seed + 7)
    epi_payloads = []
    for ei, epi in enumerate(lhs):
        for tac in tactics:
            epi_payloads.append((tac, tuned[tac]["best_params"], blue_orders[0].model_dump(),
                                 50_000 + ei, duration_s, epi))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        epistemic = list(pool.map(_eval_one, epi_payloads, chunksize=2))

    epi_rank = {}
    for tac in tactics:
        vals = [r["metrics"]["leaker_rate"] for r in epistemic if r["tactic"] == tac]
        epi_rank[tac] = {"mean_leaker": float(np.mean(vals)), "std": float(np.std(vals))}

    # Robust ranking: mean aleatory leaker
    ranking = sorted(tactics, key=lambda t: summary[t]["leaker_rate"]["p"], reverse=True)

    report = {
        "git_sha": _git_sha(),
        "validity_envelope": VALIDITY_ENVELOPE,
        "config": {
            "n_aleatory": n_aleatory, "n_blue": n_blue, "n_epistemic": n_epistemic,
            "n_tune_trials": n_tune_trials, "duration_s": duration_s, "seed": seed,
        },
        "tuned": tuned,
        "aleatory_summary": summary,
        "paired_crn": paired,
        "epistemic_rank": epi_rank,
        "ranking_by_mean_leaker": ranking,
        "framing": "Comparative evidence under stated sensor/kinematic/doctrinal assumptions (SPEC §1.2).",
    }
    (out_dir / "provenance.json").write_text(json.dumps(report, indent=2, default=float))
    # Per-episode table
    (out_dir / "aleatory_results.jsonl").write_text(
        "\n".join(json.dumps(r, default=float) for r in aleatory) + "\n"
    )
    return report
