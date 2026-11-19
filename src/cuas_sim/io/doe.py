"""Aleatory + Epistemic DOE, Optuna fair tuning, CRN paired CIs (SPEC §8.3)."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cuas_sim.command.schemas import BlueDefenseOrder, ScenarioConfig, SiteSpec
from cuas_sim.core.engine import run_episode
from cuas_sim.io.metrics import (
    VALIDITY_ENVELOPE,
    mean_ci,
    paired_diff_ci,
    print_validity_envelope,
    red_score,
    wilson_ci,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def latin_hypercube(n: int, bounds: dict[str, tuple[float, float]], seed: int) -> list[dict]:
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
    """Distribution of BlueDefenseOrders: siting jitter, WCS, salvo, rails."""
    rng = np.random.Generator(np.random.PCG64(seed))
    orders = []
    for _ in range(n):
        radar_xy = (4200 + rng.normal(0, 80), 2500 + rng.normal(0, 60))
        sites = [
            SiteSpec(
                name="radar_ridge",
                x=radar_xy[0],
                y=radar_xy[1],
                mast_height_m=12,
                role="radar",
                unit_cost=250000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="launcher_1",
                x=4500 + rng.normal(0, 60),
                y=2300 + rng.normal(0, 60),
                role="launcher",
                unit_cost=180000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="shorad_valley",
                x=3800 + rng.normal(0, 100),
                y=2500 + rng.normal(0, 80),
                mast_height_m=3,
                role="shorad",
                unit_cost=320000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="jammer",
                x=4000 + rng.normal(0, 50),
                y=2700 + rng.normal(0, 50),
                role="jammer",
                unit_cost=120000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="esm",
                x=4400 + rng.normal(0, 50),
                y=2600 + rng.normal(0, 40),
                role="esm",
                unit_cost=90000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="eo_ir",
                x=4800 + rng.normal(0, 40),
                y=2500 + rng.normal(0, 40),
                mast_height_m=6,
                role="eo_ir",
                unit_cost=70000,
                vulnerability="soft",
            ),
            SiteSpec(
                name="dal_bunker",
                x=5200,
                y=2500,
                role="defended_asset",
                bounding_radius_m=4,
                unit_cost=500000,
                vulnerability="hardened",
            ),
        ]
        wcs = int(rng.choice([1, 2]))
        salvo = int(rng.choice([1, 2]))
        rails = int(rng.choice([1, 2]))  # vary magazine depth so saturation is possible
        orders.append(
            BlueDefenseOrder(
                sites=sites,
                wcs=wcs,
                max_salvo=salvo,
                interceptor_rails=rails,
                min_engage_range_m=300,
                max_engage_range_m=7000,
                N_prime=4.0,
                seeker_range_m=900,
                dal_weights={"radar_ridge": 0.35, "launcher_1": 0.25, "dal_bunker": 0.40},
            )
        )
    return orders


TACTICS = ("high_dive", "noe", "bait_split")
START_X = 1800.0  # common Red launch line for every tactic (fair standoff)
INTEL_SIGMA_M = 150.0  # pre-mission siting error on Blue radar/launcher (SPEC §6.1, Tier-1 value)
DOE_TERRAIN = dict(
    size_x_m=8000,
    size_y_m=5000,
    res_m=80,
    base_elev_m=600,
    ridge_x_m=4000,
    ridge_height_m=400,
    ridge_width_m=700,
    valley_width_m=450,
    flank_slope=0.05,
    roughness_m=20.0,
    terrain_seed=7,
)

# Tunable continuous parameters per tactic (same search budget for every tactic).
PARAM_SPACE: dict[str, dict[str, tuple[float, float]]] = {
    "high_dive": {
        "dive_pitch_rad": (0.25, 0.9),
        "cruise_alt": (1050.0, 1350.0),
        "speed": (34.0, 50.0),
        "wave_offset_s": (0.0, 10.0),
    },
    "noe": {
        "agl_m": (30.0, 90.0),
        "y_offset": (-250.0, 250.0),
        "speed": (28.0, 45.0),
        "wave_offset_s": (0.0, 10.0),
    },
    "bait_split": {
        "delay_s": (0.0, 25.0),
        "agl_m": (30.0, 90.0),
        "speed": (28.0, 45.0),
        "y_offset": (-400.0, 0.0),
    },
}
DEFAULT_PARAMS = {t: {k: 0.5 * (lo + hi) for k, (lo, hi) in sp.items()} for t, sp in PARAM_SPACE.items()}


def _site_xy(blue: BlueDefenseOrder, role: str) -> list[float]:
    for s in blue.sites:
        if s.role == role:
            return [float(s.x), float(s.y)]
    raise ValueError(f"no {role} site")


def intel_estimates(
    blue: BlueDefenseOrder, seed: int, sigma: float = INTEL_SIGMA_M
) -> dict[str, list[float]]:
    """Noisy pre-mission intel on radar + launcher positions (Gaussian, per-axis sigma)."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 7177])))
    out = {}
    for role in ("radar", "launcher"):
        x, y = _site_xy(blue, role)
        dx, dy = rng.normal(0.0, sigma, 2)
        out[role] = [x + float(dx), y + float(dy)]
    return out


def _fw_strike(name, y, target, policy, params, alt_mode, desired_alt, extra=None):
    pp = {"target_xy": target, "start_xy": [START_X, y]}
    pp.update(extra or {})
    return {
        "name": name,
        "platform": "AIR_FIXED_WING",
        "x": START_X,
        "y": y,
        "z": float(params.get("cruise_alt", 1100.0)) if alt_mode == "ASL" else 700.0,
        "heading_rad": 0.0,
        "speed_mps": float(params["speed"]),
        "role": "strike",
        "base_rcs_m2": 0.05,
        "warhead_mass_kg": 8.0,
        "bounding_radius_m": 0.9,
        "unit_cost": 18000,
        "alt_mode": alt_mode,
        "desired_alt_m": desired_alt,
        "policy": policy,
        "policy_params": pp,
    }


def make_red_tactic_cfg(
    tactic: str, params: dict, blue: BlueDefenseOrder, seed: int, duration_s: float = 120.0
) -> ScenarioConfig:
    """Equal-cost two-strike packages from a common launch line; strike A → radar, B → launcher.

    Each tactic commits two 18 k fixed-wing 8 kg strikes (Bait+Split adds one 3 k decoy), so the
    comparison is about tactics, not airframe or warhead mix.  Aim points are noisy intel.
    """
    p = {**DEFAULT_PARAMS[tactic], **(params or {})}
    intel = intel_estimates(blue, seed)
    tgt = [intel["radar"], intel["launcher"]]
    platforms = []
    if tactic == "high_dive":
        for k, y in enumerate((2450.0, 2600.0)):
            platforms.append(
                _fw_strike(
                    f"hd_{k}",
                    y,
                    tgt[k],
                    "high_dive",
                    p,
                    "ASL",
                    float(p["cruise_alt"]),
                    {
                        "dive_pitch_rad": float(p["dive_pitch_rad"]),
                        "cruise_alt": float(p["cruise_alt"]),
                        "wave_offset_s": float(p["wave_offset_s"]) * k,
                    },
                )
            )
    elif tactic == "noe":
        for k, y in enumerate((2450.0, 2600.0)):
            platforms.append(
                _fw_strike(
                    f"noe_{k}",
                    y,
                    tgt[k],
                    "noe",
                    p,
                    "AGL",
                    float(p["agl_m"]),
                    {
                        "agl_m": float(p["agl_m"]),
                        "y_offset": float(p["y_offset"]) * (1 if k == 0 else -1),
                        "wave_offset_s": float(p["wave_offset_s"]) * k,
                    },
                )
            )
    elif tactic == "bait_split":
        platforms.append(
            {
                "name": "bait",
                "platform": "AIR_FIXED_WING",
                "x": START_X,
                "y": 2900.0,
                "z": 1150.0,
                "heading_rad": 0.0,
                "speed_mps": 32.0,
                "role": "decoy",
                "base_rcs_m2": 0.35,
                "warhead_mass_kg": 0.0,
                "bounding_radius_m": 0.8,
                "unit_cost": 3000,
                "alt_mode": "ASL",
                "desired_alt_m": 1150.0,
                "policy": "bait",
                "emit_rf": True,
                "policy_params": {
                    "target_xy": _site_xy(blue, "defended_asset"),
                    "y_offset": 350.0,
                    "start_xy": [START_X, 2900.0],
                    "alt": 1150.0,
                },
            }
        )
        for k, y in enumerate((2300.0, 2400.0)):
            platforms.append(
                _fw_strike(
                    f"split_{k}",
                    y,
                    tgt[k],
                    "bait_split_strike",
                    p,
                    "AGL",
                    float(p["agl_m"]),
                    {
                        "agl_m": float(p["agl_m"]),
                        "delay_s": float(p["delay_s"]) + 4.0 * k,
                        "y_offset": float(p["y_offset"]),
                    },
                )
            )
    else:
        raise ValueError(tactic)
    return ScenarioConfig.model_validate(
        {
            "name": f"m1_{tactic}",
            "duration_s": duration_s,
            "dt": 0.02,
            "master_seed": seed,
            "terrain": DOE_TERRAIN,
            "blue": blue.model_dump(),
            "red": {"platforms": platforms, "budget": 40000, "emcon": "silent"},
            "wind_mean_mps": [2.0, 0.0],
            "wind_gust_sigma": 1.0,
            "record_telemetry": False,
        }
    )


def _eval_one(payload: tuple) -> dict:
    tactic, params, blue_dict, seed, duration, epi = payload[:6]
    bi = payload[6] if len(payload) > 6 else None
    blue = BlueDefenseOrder.model_validate(blue_dict)
    cfg = make_red_tactic_cfg(tactic, params, blue, seed, duration)
    if epi:
        cfg.epistemic = epi
    m = run_episode(cfg).metrics
    m = {k: v for k, v in m.items() if k not in ("events", "dal_per_asset")} | {"events": m.get("events", {})}
    return {
        "seed": seed,
        "blue_idx": bi,
        "tactic": tactic,
        "metrics": m,
        "score": red_score(m),
        "params": params,
        "epi": epi,
    }


def _score(m: dict) -> float:
    """Shared tuner/eval objective (``io.metrics.red_score``)."""
    return red_score(m)


def tune_tactic(
    tactic: str,
    blue_orders: list[BlueDefenseOrder],
    n_trials: int = 12,
    seed: int = 0,
    duration_s: float = 120.0,
    n_eval_seeds: int = 8,
    log_path: Path | None = None,
    pool: ProcessPoolExecutor | None = None,
) -> dict:
    """Fair Optuna TPE tuning with Common Random Numbers.

    Every trial of every tactic is scored on the *same* (seed, Blue order) grid — seeds 1000+s,
    Blue order s mod 3 of the DOE distribution — with the *same* horizon and objective as the
    aleatory evaluation (whose seeds 10000+ are disjoint, so tuning does not see test seeds).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = PARAM_SPACE[tactic]
    trial_rows = []

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, lo, hi) for k, (lo, hi) in space.items()}
        payloads = [
            (tactic, params, blue_orders[s % min(3, len(blue_orders))].model_dump(), 1000 + s, duration_s, {})
            for s in range(n_eval_seeds)
        ]
        rows = list(pool.map(_eval_one, payloads)) if pool is not None else [_eval_one(p) for p in payloads]
        scores = [r["score"] for r in rows]
        val = float(np.mean(scores))
        trial_rows.append(
            {
                "trial": trial.number,
                "value": val,
                "params": params,
                "scores": scores,
                "leaker_mean": float(np.mean([r["metrics"]["leaker_rate"] for r in rows])),
                "dal_mean": float(np.mean([r["metrics"]["dal_value_destroyed"] for r in rows])),
            }
        )
        print(
            f"    [{tactic}] trial {trial.number:2d} value={val:.3f} "
            f"leak={trial_rows[-1]['leaker_mean']:.2f} dal={trial_rows[-1]['dal_mean']:.2f}",
            flush=True,
        )
        return val

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=max(4, n_trials // 3))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(DEFAULT_PARAMS[tactic])  # trial 0 = untuned midpoint baseline
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    out = {
        "best_params": study.best_params,
        "best_value": study.best_value,
        "n_trials": n_trials,
        "untuned_value": trial_rows[0]["value"],
        "horizon_s": duration_s,
        "n_eval_seeds": n_eval_seeds,
        "objective": "io.metrics.red_score",
        "trials": trial_rows,
    }
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(out, indent=2, default=float))
    return out


def _summarize(rows: list[dict], n_blue: int) -> dict:
    leak = np.array([r["metrics"]["leaker_rate"] for r in rows])
    slf = np.array([r["metrics"]["strike_leak_frac"] for r in rows])
    dal = np.array([r["metrics"]["dal_value_destroyed"] for r in rows])
    cer = np.array([r["metrics"]["cer"] for r in rows])
    cfit = np.array([r["metrics"]["cfit_rate"] for r in rows])
    score = np.array([r["score"] for r in rows])
    loss = dict.fromkeys(("SHORAD", "INTERCEPTOR", "CFIT", "ENERGY", "WARHEAD_EXPENDED", "SURVIVED"), 0)
    for r in rows:
        for k, v in r["metrics"].get("loss_breakdown", {}).items():
            loss[k] = loss.get(k, 0) + int(v)
    n_plat = max(sum(loss.values()), 1)
    per_blue = {}
    for bi in range(n_blue):
        blk = [r for r in rows if r["blue_idx"] == bi]
        if blk:
            per_blue[bi] = {
                "score": float(np.mean([r["score"] for r in blk])),
                "dal": float(np.mean([r["metrics"]["dal_value_destroyed"] for r in blk])),
                "leaker": float(np.mean([r["metrics"]["leaker_rate"] for r in blk])),
            }
    worst_bi = min(per_blue, key=lambda b: per_blue[b]["score"]) if per_blue else None
    successes = int(leak.sum())
    p, lo, hi = wilson_ci(successes, len(leak))
    return {
        "n": len(rows),
        "leaker_rate": {"p": p, "ci95": [lo, hi], "successes": successes},
        "strike_leak_frac": dict(zip(("mean", "lo", "hi"), mean_ci(slf))),
        "dal_destroyed": {"mean": mean_ci(dal)[0], "ci95": list(mean_ci(dal)[1:])},
        "score": {"mean": mean_ci(score)[0], "ci95": list(mean_ci(score)[1:])},
        "cer_mean": float(cer.mean()),
        "cfit_rate_mean": float(cfit.mean()),
        "interceptors_expended_mean": float(np.mean([r["metrics"]["interceptors_expended"] for r in rows])),
        "shorad_bursts_mean": float(np.mean([r["metrics"]["shorad_fires"] for r in rows])),
        "loss_breakdown": loss,
        "loss_breakdown_frac": {k: v / n_plat for k, v in loss.items()},
        "per_blue_order": per_blue,
        "worst_blue_order": worst_bi,
        "worst_blue_score": per_blue[worst_bi]["score"] if worst_bi is not None else None,
        "worst_blue_dal": per_blue[worst_bi]["dal"] if worst_bi is not None else None,
    }


def run_doe(
    out_dir: Path,
    n_aleatory: int = 40,
    n_blue: int = 5,
    n_epistemic: int = 16,
    n_tune_trials: int = 12,
    duration_s: float = 120.0,
    workers: int = 8,
    seed: int = 42,
    n_tune_seeds: int = 8,
) -> dict:
    import time
    import zlib

    print_validity_envelope()
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blue_orders = sample_blue_orders(n_blue, seed=seed)
    tactics = list(TACTICS)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        print(
            f"\n=== Fair Optuna tuning ({n_tune_trials} trials x {n_tune_seeds} CRN seeds, "
            f"horizon={duration_s}s, objective=io.metrics.red_score) ===",
            flush=True,
        )
        tuned = {}
        for tac in tactics:
            tuned[tac] = tune_tactic(
                tac,
                blue_orders,
                n_trials=n_tune_trials,
                seed=seed + zlib.crc32(tac.encode()) % 1000,
                duration_s=duration_s,
                n_eval_seeds=n_tune_seeds,
                log_path=out_dir / f"tune_{tac}.json",
                pool=pool,
            )
            print(
                f"  {tac}: untuned={tuned[tac]['untuned_value']:.3f} best={tuned[tac]['best_value']:.3f} "
                f"params={ {k: round(v, 3) for k, v in tuned[tac]['best_params'].items()} }",
                flush=True,
            )

        print(
            f"\n=== Aleatory CRN sweep: {n_aleatory} seeds x {n_blue} Blue orders x {len(tactics)} tactics "
            "===",
            flush=True,
        )
        payloads = []
        for bi, blue in enumerate(blue_orders):
            for s in range(n_aleatory):
                for tac in tactics:
                    payloads.append(
                        (
                            tac,
                            tuned[tac]["best_params"],
                            blue.model_dump(),
                            10_000 + bi * 1000 + s,
                            duration_s,
                            {},
                            bi,
                        )
                    )
        aleatory = list(pool.map(_eval_one, payloads, chunksize=4))

        print(f"\n=== Epistemic LHS: {n_epistemic} samples x {n_blue} Blue orders (rotating) ===", flush=True)
        bounds = {
            "clutter_agl_m": (40.0, 120.0),
            "notch_mps": (1.5, 5.0),
            "base_rcs_m2": (0.02, 0.08),
            "c2_latency_mu": (0.0, 1.2),
            "terrain_roughness_m": (5.0, 40.0),
            "wind_mps": (0.0, 8.0),
        }
        lhs = latin_hypercube(n_epistemic, bounds, seed=seed + 7)
        epi_payloads = []
        for ei, epi in enumerate(lhs):
            for rep in range(2):  # 2 CRN replicates per LHS point
                bi = (ei + rep) % n_blue
                for tac in tactics:
                    epi_payloads.append(
                        (
                            tac,
                            tuned[tac]["best_params"],
                            blue_orders[bi].model_dump(),
                            50_000 + 10 * ei + rep,
                            duration_s,
                            epi,
                            bi,
                        )
                    )
        epistemic = list(pool.map(_eval_one, epi_payloads, chunksize=2))

    summary = {tac: _summarize([r for r in aleatory if r["tactic"] == tac], n_blue) for tac in tactics}
    for tac in tactics:
        summary[tac]["params"] = tuned[tac]["best_params"]
        summary[tac]["tune_best_value"] = tuned[tac]["best_value"]
        summary[tac]["tune_untuned_value"] = tuned[tac]["untuned_value"]

    # CRN paired differences (same seed, same Blue order, same intel draw)
    key = {(r["tactic"], r["seed"]): r for r in aleatory}
    paired = {}
    for a_t, b_t in (("noe", "high_dive"), ("bait_split", "high_dive"), ("bait_split", "noe")):
        seeds = sorted({r["seed"] for r in aleatory})
        for metric in ("dal_value_destroyed", "strike_leak_frac"):
            da = np.array([key[(a_t, sd)]["metrics"][metric] for sd in seeds])
            db = np.array([key[(b_t, sd)]["metrics"][metric] for sd in seeds])
            m, lo, hi = paired_diff_ci(da, db)
            paired[f"{a_t}_minus_{b_t}__{metric}"] = {"mean_diff": m, "ci95": [lo, hi]}
        sa = np.array([key[(a_t, sd)]["score"] for sd in seeds])
        sb = np.array([key[(b_t, sd)]["score"] for sd in seeds])
        m, lo, hi = paired_diff_ci(sa, sb)
        paired[f"{a_t}_minus_{b_t}__score"] = {"mean_diff": m, "ci95": [lo, hi]}

    # Epistemic robustness: per LHS point, rank tactics by mean score over its replicates
    epi_rank = {tac: {} for tac in tactics}
    wins = dict.fromkeys(tactics, 0)
    per_point = []
    for ei in range(n_epistemic):
        sc = {}
        for tac in tactics:
            rr = [r for r in epistemic if r["tactic"] == tac and (r["seed"] - 50_000) // 10 == ei]
            sc[tac] = float(np.mean([r["score"] for r in rr]))
        best = max(sc, key=sc.get)
        wins[best] += 1
        per_point.append({"epi": lhs[ei], "scores": sc, "best": best})
    for tac in tactics:
        rr = [r for r in epistemic if r["tactic"] == tac]
        dals = [r["metrics"]["dal_value_destroyed"] for r in rr]
        epi_rank[tac] = {
            "mean_score": float(np.mean([r["score"] for r in rr])),
            "mean_dal": float(np.mean(dals)),
            "std_dal": float(np.std(dals)),
            "mean_leaker": float(np.mean([r["metrics"]["leaker_rate"] for r in rr])),
            "std_leaker": float(np.std([r["metrics"]["leaker_rate"] for r in rr])),
            "lhs_points_won": wins[tac],
        }
    # Sensitivity: Spearman rank correlation of each epistemic parameter with score per tactic
    from scipy.stats import spearmanr

    sens = {}
    for tac in tactics:
        rr = [r for r in epistemic if r["tactic"] == tac]
        y = np.array([r["score"] for r in rr])
        sens[tac] = {}
        for k in bounds:
            x = np.array([r["epi"][k] for r in rr])
            rho = spearmanr(x, y).statistic if np.std(y) > 0 else 0.0
            sens[tac][k] = float(0.0 if np.isnan(rho) else rho)

    ranking = sorted(tactics, key=lambda t: summary[t]["score"]["mean"], reverse=True)
    report = {
        "git_sha": _git_sha(),
        "validity_envelope": VALIDITY_ENVELOPE,
        "wall_s": time.perf_counter() - t_start,
        "config": {
            "n_aleatory": n_aleatory,
            "n_blue": n_blue,
            "n_epistemic": n_epistemic,
            "n_tune_trials": n_tune_trials,
            "n_tune_seeds": n_tune_seeds,
            "duration_s": duration_s,
            "seed": seed,
            "start_line_x_m": START_X,
            "intel_sigma_m": INTEL_SIGMA_M,
            "force_package": "2x FW strike (18k, 8 kg) per tactic; Bait+Split adds 1x 3k radiating decoy",
            "leaker_definition": "alive STRIKE inside 200 m horizontal terminal envelope of a DAL asset "
            "(TERMINAL_ENVELOPE) or warhead damage >= 0.05 on a DAL asset; not overflight",
            "dal_definition": (
                "BlueDefenseOrder.dal_weights: radar 0.35 (soft), launcher 0.25 (soft), "
                "bunker 0.40 (hardened)"
            ),
            "objective": "red_score = DAL + 0.25*strike_leak_frac - 0.10*cfit_rate (tuner == evaluation)",
        },
        "tuned": {k: {kk: vv for kk, vv in v.items() if kk != "trials"} for k, v in tuned.items()},
        "aleatory_summary": summary,
        "paired_crn": paired,
        "epistemic_rank": epi_rank,
        "epistemic_points": per_point,
        "epistemic_sensitivity_spearman": sens,
        "ranking_by_mean_score": ranking,
        "framing": "Comparative evidence under stated sensor/kinematic/doctrinal assumptions (SPEC §1.2).",
    }
    (out_dir / "provenance.json").write_text(json.dumps(report, indent=2, default=float))
    (out_dir / "aleatory_results.jsonl").write_text(
        "\n".join(json.dumps(r, default=float) for r in aleatory) + "\n"
    )
    (out_dir / "epistemic_results.jsonl").write_text(
        "\n".join(json.dumps(r, default=float) for r in epistemic) + "\n"
    )
    return report
