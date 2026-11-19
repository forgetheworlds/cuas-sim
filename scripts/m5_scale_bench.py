"""Scale bench: real-time factor at 64/128/256 entities (bench_{n}.yaml), 200 s episodes, telemetry off.

Reports both wall-clock RTF and CPU-time RTF (sim seconds / process CPU seconds).  CPU-time RTF is robust to other
jobs sharing the box; on an idle core the two agree.  Usage: .venv/bin/python scripts/m5_scale_bench.py --seeds 3
"""
from __future__ import annotations

import argparse
import json
import time

from cuas_sim.core.engine import SimEngine, load_scenario


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=200.0)
    ap.add_argument("--sizes", default="64,128,256")
    ap.add_argument("--out", default="runs/m5_scale/bench.json")
    a = ap.parse_args()
    res = {}
    for n in map(int, a.sizes.split(",")):
        rows = []
        for s in range(1, a.seeds + 1):
            cfg = load_scenario(f"scenarios/bench_{n}.yaml")
            cfg.master_seed, cfg.duration_s, cfg.record_telemetry, cfg.early_stop = s, a.duration, False, False
            w0, c0 = time.perf_counter(), time.process_time()
            e = SimEngine(cfg)
            r = e.run()
            w, c = time.perf_counter() - w0, time.process_time() - c0
            t_end = float(r.metrics.get("t_end_s", a.duration))
            rows.append({"seed": s, "wall_s": w, "cpu_s": c, "t_end_s": t_end, "capacity": e.capacity,
                         "entities": int(e.state.allocated.sum()), "red_alive": int(r.metrics.get("red_alive", -1))})
        sim = sum(r["t_end_s"] for r in rows)
        res[n] = {"rows": rows, "rtf_wall": sim / sum(r["wall_s"] for r in rows),
                  "rtf_cpu": sim / sum(r["cpu_s"] for r in rows)}
        print(f"bench_{n}: capacity={rows[0]['capacity']} entities={rows[0]['entities']} "
              f"RTF wall {res[n]['rtf_wall']:.1f}x  RTF cpu {res[n]['rtf_cpu']:.1f}x", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
