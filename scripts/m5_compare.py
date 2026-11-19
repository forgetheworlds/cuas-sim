"""M5: paired (common-random-numbers) comparison of the FOB scenario with vs without the installation layer.

Same Blue sites, same Red raid, same seeds; condition B sets ``installation: None`` (bare graded-free terrain,
no structures/occlusion/services). Answers "how much does modelling the base change the outcome?" -- comparative
evidence under the Model Validity Envelope, not proof.

Usage: .venv/bin/python scripts/m5_compare.py [--seeds 24] [--workers 6] [--out runs/m5_base]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.metrics import VALIDITY_ENVELOPE, mean_ci, red_score

SCEN = "scenarios/fob_m5.yaml"
SITES = {"radar_ridge": 0, "launcher_1": 1, "dal_bunker": 11}  # slot ids in fob_m5 (dal_per_asset keys)


def _one(args: tuple[int, bool]) -> dict:
    seed, inst = args
    cfg = load_scenario(SCEN)
    cfg.master_seed = int(seed)
    if not inst:
        cfg.installation = None
    t = time.perf_counter()
    m = run_episode(cfg).metrics
    wall = time.perf_counter() - t
    per = m.get("dal_per_asset", {})
    lost = {k: float((per.get(s) or per.get(str(s)) or {}).get("damage", 0.0) >= 0.999) for k, s in SITES.items()}
    return {"seed": seed, "inst": inst, "red_score": red_score(m), "dal": m["dal_value_destroyed"],
            "strike_leak_frac": m["strike_leak_frac"], "red_alive": m["red_alive"], "cer": m["cer"],
            "rtf": m["duration_s"] / wall, **{f"lost_{k}": v for k, v in lost.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="runs/m5_base")
    a = ap.parse_args()
    jobs = [(s, inst) for s in range(1, a.seeds + 1) for inst in (True, False)]
    with cf.ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_one, jobs))
    A = {r["seed"]: r for r in rows if r["inst"]}
    B = {r["seed"]: r for r in rows if not r["inst"]}
    keys = ["red_score", "dal", "strike_leak_frac", "red_alive"] + [f"lost_{k}" for k in SITES]
    res = {}
    for k in keys:
        a_ = np.array([A[s][k] for s in sorted(A)], float)
        b_ = np.array([B[s][k] for s in sorted(A)], float)
        res[k] = {"with_installation": mean_ci(a_), "without": mean_ci(b_), "paired_diff": mean_ci(a_ - b_)}
    out = {"scenario": SCEN, "n_seeds": a.seeds, "metrics": res, "rows": rows,
           "note": "DAL differs in definition: with the installation it is weighted over sites + structures.",
           "validity_envelope": VALIDITY_ENVELOPE}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "fob_compare.json", "w"), indent=1, default=float)
    for k in keys:
        r = res[k]
        d = r["paired_diff"]
        print(f"{k:22s} with {r['with_installation'][0]:.3f}  without {r['without'][0]:.3f}  "
              f"paired diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    print("(comparative evidence under the Model Validity Envelope; not proof)")


if __name__ == "__main__":
    main()
