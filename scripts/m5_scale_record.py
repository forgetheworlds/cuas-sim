"""M5-scale: record one saturation raid on the FOB for the viewer (median-DAL seed from runs/m5_scale/eval.jsonl).

Usage: .venv/bin/python scripts/m5_scale_record.py [--size 120] [--seed N] [--out runs/m5_scale/replay_sat120]
Illustrative single episode, not representative of mean performance; comparative evidence under the Model Validity
Envelope, not proof.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.metrics import red_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=120)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval", default="runs/m5_scale/eval.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, open(a.eval)) if r["size"] == a.size]
    med = float(np.median([r["dal_value_destroyed"] for r in rows]))
    pick = a.seed or int(min(rows, key=lambda r: (abs(r["dal_value_destroyed"] - med), r["seed"]))["seed"])
    cfg = load_scenario(f"scenarios/saturation_{a.size}.yaml")
    cfg.master_seed = pick
    cfg.record_telemetry = True
    res = run_episode(cfg)
    m = dict(res.metrics)
    m["red_score"] = red_score(m)
    rd = Path(a.out or f"runs/m5_scale/replay_sat{a.size}")
    meta = {"scenario": cfg.name, "seed": pick, "blue_order": "fob_m5", "tier": None, "suite": None, "metrics": m,
            "scenario_config": {**cfg.model_dump(), "record_telemetry": False},
            "selection": f"median-DAL seed of {len(rows)} CRN seeds (DAL {m['dal_value_destroyed']:.3f}, median {med:.3f})",
            "validity_envelope": "io.metrics.VALIDITY_ENVELOPE"}
    res.telemetry.flush(rd, meta, heightmap=res.terrain.z)
    print("recorded", rd, "seed", pick, "DAL", m["dal_value_destroyed"])
    subprocess.run([sys.executable, "scripts/export_viewer_bundle.py", str(rd)], check=True)


if __name__ == "__main__":
    main()
