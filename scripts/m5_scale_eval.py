"""M5-scale Phase 4: raid size vs defended-asset outcome on the FOB base (calibrated osint_2026 kernel).

CRN design: every raid size (saturation_30 / _60 / _120) is run on the SAME master seeds 1..N, so each named RNG
stream (radar, tracker C2 latency, endgame, wind, EW, ...) starts identically per seed and paired differences
between raid sizes remove most seed-to-seed variance.  Rows are appended to JSONL (resumable).
The sealed gauntlet suites, checksums and held-out seeds are not used.

Defence arms (``--arm``): ``ratio`` = the scenarios as written (Blue sized to the raid by ``defense_scaling``),
``fixed`` = the fob_m5 laydown as written (``defense_scaling.mode=fixed``), ``ipt<x>`` = ratio with
``interceptors_per_threat=x``.  Extra ``--set key.path=value`` overrides apply on top.

Usage: .venv/bin/python scripts/m5_scale_eval.py --seeds 30 --workers 8 --arm ratio --out runs/m5_scale/eval_ratio.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

SIZES = (30, 60, 120)
OUT = "runs/m5_scale/eval.jsonl"
KEYS = ("dal_value_destroyed", "strike_leak_frac", "leaker_rate", "red_alive", "red_shot_down", "red_shot_down_cost",
        "gun_rounds_fired", "gun_magazine_frac", "interceptor_magazine_frac", "interceptors_expended",
        "blue_munitions_cost", "munitions_exchange_ratio", "blue_cost_per_kill", "cer", "red_cost", "n_red",
        "blue_asset_lost_cost", "cfit_rate", "t_end_s")


def arm_overrides(arm: str, extra: list[str] | None = None) -> list[str]:
    sets = []
    if arm == "fixed":
        sets.append("defense_scaling.mode=fixed")
    elif arm.startswith("ipt"):
        sets.append(f"defense_scaling.interceptors_per_threat={float(arm[3:])}")
    elif arm != "ratio":
        raise ValueError(f"unknown arm {arm!r}")
    return sets + list(extra or [])


def run_one(size: int, seed: int, sets: list[str] | None = None, arm: str = "ratio") -> dict:
    from cuas_sim.core.engine import SimEngine, load_scenario
    from cuas_sim.core.enums import Team

    cfg = load_scenario(f"scenarios/saturation_{size}.yaml", sets)
    cfg.master_seed = int(seed)
    t0 = time.perf_counter()
    e = SimEngine(cfg)
    r = e.run()
    wall = time.perf_counter() - t0
    m = r.metrics
    row = {"size": size, "seed": seed, "arm": arm, "wall_s": wall}
    inv = e.cfg.resolved_inventory
    n_ix = sum(1 for m in e.magazine) + sum(len(v) for v in e._reserve.values())
    row["inventory"] = {"interceptors": n_ix, "guns": sum(1 for t in e.shorad_turrets if t.params.ammo > 0),
                        "jammers": len(e.comms.jammer_ids),
                        "gun_ready_rounds": int(sum(t.params.ammo for t in e.shorad_turrets)),
                        "threats": (inv or {}).get("threats")}
    for k in KEYS:
        v = m.get(k)
        row[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer, bool)) else v
    st = e.state
    red = [int(i) for i in np.flatnonzero(st.allocated & (st.team == Team.RED))]
    red = red[: len(cfg.red.platforms)]
    shot = {int(ev["entity_id"]) for ev in r.events if ev.get("killed") or (ev["type"] == "SHORAD_BURST" and "pk" in ev)}
    per = {}
    for i, rp in zip(red, cfg.red.platforms):
        a = rp.airframe or rp.type
        d = per.setdefault(a, {"n": 0, "shot": 0, "alive": 0, "jam_drop": 0})
        d["n"] += 1
        d["shot"] += int(i in shot)
        d["alive"] += int(bool(st.alive[i]))
    drops = {int(ev["entity_id"]) for ev in r.events if ev["type"] == "FAILSAFE_DROP"}
    for i, rp in zip(red, cfg.red.platforms):
        per[rp.airframe or rp.type]["jam_drop"] += int(i in drops)
    row["per_type"] = per
    row["n_events"] = {t: sum(1 for ev in r.events if ev["type"] == t) for t in
                       ("LAUNCHER_RELOAD_START", "LAUNCHER_RELOADED", "SHORAD_RELOADED", "TRACK_CONFIRMED", "SHORAD_BURST", "INTERCEPTOR_LAUNCH", "INTERCEPTOR_RETARGET",
                        "SHORAD_RELOAD_START", "WARHEAD_DETONATION", "STRUCTURE_HIT", "GNSS_DRIFT_ACTIVE")}
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--arm", default="ratio")
    ap.add_argument("--set", action="append", default=None)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["size"], r["seed"]))
    jobs = [(n, s) for n in sorted(sizes, reverse=True) for s in range(1, a.seeds + 1) if (n, s) not in done]
    print(f"{len(jobs)} jobs ({len(done)} done) on {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        sets = arm_overrides(a.arm, a.set)
        futs = {ex.submit(run_one, n, s, sets, a.arm): (n, s) for n, s in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()
            print(f"[{k}/{len(jobs)} {time.time() - t0:.0f}s] size={row['size']} seed={row['seed']} "
                  f"dal={row['dal_value_destroyed']:.3f} wall={row['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
