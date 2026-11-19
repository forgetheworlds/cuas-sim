"""Snapshot metrics + telemetry logical hashes of existing (pre-M5) scenarios to prove bit-identity.

Usage: .venv/bin/python scripts/m5_regress_snapshot.py <out.json>
"""

from __future__ import annotations

import json
import sys

import yaml

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.red_team.runner import build_scenario, load_suite


def main(out: str) -> None:
    rows = {}
    for path in ("scenarios/baseline_m0.yaml", "scenarios/baseline_m1.yaml"):
        for seed in (1, 2):
            cfg = load_scenario(path)
            cfg.master_seed = seed
            cfg.record_telemetry = True
            r = run_episode(cfg)
            rows[f"{path}#{seed}"] = {
                "hash": r.logical_hash,
                "dal": r.metrics["dal_value_destroyed"],
                "events": r.metrics["events"],
            }
    champ = yaml.safe_load(open("runs/m2_gauntlet/champion_plan.yaml"))
    plan = champ.get("red", champ)
    for kind in ("dev",):
        suite = load_suite(3, kind)
        for oi in range(len(suite["blue_orders"])):
            cfg = build_scenario(suite, suite["blue_orders"][oi], plan, seed=5 + oi, record=True)
            r = run_episode(cfg)
            rows[f"t3_{kind}_o{oi}"] = {
                "hash": r.logical_hash,
                "dal": r.metrics["dal_value_destroyed"],
                "events": r.metrics["events"],
            }
    json.dump(rows, open(out, "w"), indent=1, default=float)
    print(json.dumps({k: v["hash"] for k, v in rows.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
