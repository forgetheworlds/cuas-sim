"""M5: seed sweep of the FOB Valley scenario, pick a representative episode, record it for the viewer.

Usage: .venv/bin/python scripts/m5_fob_run.py [--seeds 24] [--out runs/m5_base]
Writes <out>/fob_sweep.json (per-seed metrics + mean/CI) and <out>/replay_fob/ (frames/events/meta + viewer.json).
Comparative evidence under the Model Validity Envelope (io.metrics.VALIDITY_ENVELOPE), not proof.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.metrics import mean_ci, red_score

SCEN = "scenarios/fob_m5.yaml"


def _one(seed: int) -> dict:
    cfg = load_scenario(SCEN)
    cfg.master_seed = int(seed)
    r = run_episode(cfg)
    m = r.metrics
    inst = m.get("installation", {})
    return {"seed": seed, "red_score": red_score(m), "dal": m["dal_value_destroyed"], "leaker": m["leaker_rate"],
            "strike_leak_frac": m["strike_leak_frac"], "cer": m["cer"], "red_alive": m["red_alive"],
            "structures_destroyed": inst.get("structures_destroyed"), "fires": inst.get("fires_started"),
            "secondary": inst.get("secondary_detonations"), "service_time_s": inst.get("service_time_s"),
            "loss_breakdown": m["loss_breakdown"], "per_structure": inst.get("per_structure")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--out", default="runs/m5_base")
    ap.add_argument("--seed", type=int, default=None, help="record this seed instead of the median-DAL seed")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one, range(1, a.seeds + 1)))
    dal = np.array([r["dal"] for r in rows])
    summ = {k: mean_ci(np.array([r[k] for r in rows], float)) for k in ("red_score", "dal", "strike_leak_frac", "cer")}
    summ["fires_mean"] = float(np.mean([r["fires"] for r in rows]))
    summ["structures_destroyed_mean"] = float(np.mean([r["structures_destroyed"] for r in rows]))
    summ["secondary_detonations_mean"] = float(np.mean([r["secondary"] for r in rows]))
    med = float(np.median(dal))
    pick = a.seed or int(min(rows, key=lambda r: (abs(r["dal"] - med), r["seed"]))["seed"])
    json.dump({"scenario": SCEN, "n": len(rows), "summary": summ, "median_dal": med, "recorded_seed": pick,
               "rows": rows}, open(out / "fob_sweep.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float), "\nrecord seed", pick)

    cfg = load_scenario(SCEN)
    cfg.master_seed = pick
    cfg.record_telemetry = True
    res = run_episode(cfg)
    m = dict(res.metrics)
    m["red_score"] = red_score(m)
    rd = out / "replay_fob"
    meta = {"scenario": cfg.name, "seed": pick, "blue_order": "fob_m5", "tier": None, "suite": None,
            "metrics": m, "scenario_config": {**cfg.model_dump(), "record_telemetry": False},
            "selection": f"median-DAL seed of {len(rows)} (DAL {m['dal_value_destroyed']:.3f}, median {med:.3f})",
            "validity_envelope": "io.metrics.VALIDITY_ENVELOPE"}
    res.telemetry.flush(rd, meta, heightmap=res.terrain.z)
    subprocess.run([sys.executable, "scripts/export_viewer_bundle.py", str(rd)], check=True)


if __name__ == "__main__":
    main()
