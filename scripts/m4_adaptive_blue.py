"""M4: adaptive Blue commander search vs the M2 Red champion, then CRN paired evaluation on fresh seeds.

.venv/bin/python scripts/m4_adaptive_blue.py --trials 60 --search-seeds 3 --eval-seeds 20 --out
runs/m4/adaptive_blue
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import optuna
import yaml

from cuas_sim.io.metrics import mean_ci, paired_diff_ci
from cuas_sim.red_team.adaptive_blue import evaluate, sample_params
from cuas_sim.red_team.runner import _HELDOUT_SEED_BASE, REPO, bind_params, load_candidate, load_suite

SEARCH_SEED_OFF = 7000
EVAL_SEED_OFF = 8000


def gen01_plan() -> dict:
    cand = load_candidate(REPO / "scenarios/candidates/gen01_naive_highdive.yaml")
    tuned = json.loads((REPO / "runs/m2_gauntlet/gen01/tune.json").read_text())["best_params"]
    return bind_params(cand["red"], tuned)


def summarize(rows_a, rows_b, key="red_score"):
    a = [r[key] for r in sorted(rows_a, key=lambda r: (r["order"], r["seed"]))]
    b = [r[key] for r in sorted(rows_b, key=lambda r: (r["order"], r["seed"]))]
    return {"a": list(mean_ci(a)), "b": list(mean_ci(b)), "a_minus_b": list(paired_diff_ci(a, b))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--search-seeds", type=int, default=3)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/m4/adaptive_blue")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    suite = load_suite(3, "heldout")
    champ = yaml.safe_load((REPO / "runs/m2_gauntlet/champion_plan.yaml").read_text())["red"]
    g1 = gen01_plan()
    s_seeds = [_HELDOUT_SEED_BASE + SEARCH_SEED_OFF + s for s in range(a.search_seeds)]
    e_seeds = [_HELDOUT_SEED_BASE + EVAL_SEED_OFF + s for s in range(a.eval_seeds)]
    t0 = time.time()
    log = (out / "trials.jsonl").open("w")
    with ProcessPoolExecutor(a.workers) as pool:
        base_search = evaluate(suite, champ, None, s_seeds, pool)
        base_val = float(np.mean([r["red_score"] for r in base_search]))
        print(f"[blue] baseline champion score on search grid: {base_val:.3f}", flush=True)

        def objective(trial):
            p = sample_params(trial)
            rows = evaluate(suite, champ, p, s_seeds, pool)
            v = float(np.mean([r["red_score"] for r in rows]))
            log.write(
                json.dumps({"trial": trial.number, "value": v, "params": p, "wall_s": time.time() - t0})
                + "\n"
            )
            log.flush()
            print(
                f"[blue] trial {trial.number:3d} champion score {v:.3f} (best "
                f"{min(v, study.best_value if study.trials[:-1] else v):.3f})",
                flush=True,
            )
            return v

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=11, n_startup_trials=12)
        )
        study.optimize(objective, n_trials=a.trials)
        best = study.best_trial.params
        print(f"[blue] best search value {study.best_value:.3f} params {best}", flush=True)
        # fresh-seed CRN evaluation: baseline vs adapted Blue, champion and Gen-1
        ev = {}
        for nm, plan in (("champion", champ), ("gen01", g1)):
            ev[nm] = {
                "baseline": evaluate(suite, plan, None, e_seeds, pool),
                "adapted": evaluate(suite, plan, best, e_seeds, pool),
            }
    res = {
        "suite": "tier3_heldout (4 orders)",
        "search_seeds": s_seeds,
        "eval_seeds_n": len(e_seeds),
        "n_eval_pairs": len(e_seeds) * len(suite["blue_orders"]),
        "trials": a.trials,
        "search_wall_s": time.time() - t0,
        "baseline_search_value": base_val,
        "best_search_value": study.best_value,
        "best_params": best,
        "champion_adapted_minus_baseline": summarize(ev["champion"]["adapted"], ev["champion"]["baseline"]),
        "gen01_adapted_minus_baseline": summarize(ev["gen01"]["adapted"], ev["gen01"]["baseline"]),
        "champion_minus_gen01_baseline": summarize(ev["champion"]["baseline"], ev["gen01"]["baseline"]),
        "champion_minus_gen01_adapted": summarize(ev["champion"]["adapted"], ev["gen01"]["adapted"]),
        "per_order_champion": {},
    }
    for o in suite["blue_orders"]:
        n = o["name"]
        res["per_order_champion"][n] = summarize(
            [r for r in ev["champion"]["adapted"] if r["order"] == n],
            [r for r in ev["champion"]["baseline"] if r["order"] == n],
        )
    for k in ("dal", "leak", "interceptors", "shorad_fires", "killed_by_blue"):
        res[f"champion_{k}"] = summarize(ev["champion"]["adapted"], ev["champion"]["baseline"], k)
    (out / "result.json").write_text(json.dumps(res, indent=2))
    (out / "eval_rows.json").write_text(json.dumps(ev, indent=1))
    print(
        json.dumps(
            {k: v for k, v in res.items() if k.startswith("champion") or k.startswith("gen01")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
