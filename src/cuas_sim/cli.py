"""CLI: `sim run`, `sim bench`, stubs for sweep/doe/redteam (SPEC §10)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.diagnostics import plot_trajectories
from cuas_sim.io.metrics import print_validity_envelope


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_scenario(args.scenario)
    cfg.master_seed = args.seed if args.seed is not None else cfg.master_seed
    cfg.record_telemetry = bool(args.record)
    if args.duration is not None:
        cfg.duration_s = float(args.duration)
    print_validity_envelope()
    print(f"Running {cfg.name} seed={cfg.master_seed} duration={cfg.duration_s}s record={cfg.record_telemetry}")
    t0 = time.perf_counter()
    result = run_episode(cfg)
    elapsed = time.perf_counter() - t0
    print(f"Wall time: {elapsed:.3f}s  ({cfg.duration_s / elapsed:.1f}× real-time)")
    print(f"Metrics: {result.metrics}")
    out = Path(args.out or f"runs/{cfg.name}_seed{cfg.master_seed}")
    meta = {
        "name": cfg.name,
        "master_seed": cfg.master_seed,
        "duration_s": cfg.duration_s,
        "metrics": result.metrics,
        "validity_envelope": "see SPEC §8.4 / io.metrics.VALIDITY_ENVELOPE",
    }
    result.telemetry.flush(out, meta, heightmap=result.terrain.z)
    # Diagnostic plot from telemetry or live state samples
    trajs = {}
    if result.telemetry.enabled and result.telemetry.n > 0:
        for e in np.flatnonzero(result.telemetry.allocated_mask):
            trajs[int(e)] = result.telemetry.xyz[: result.telemetry.n, e, :]
    else:
        # Reconstruct a coarse plot by re-running with telemetry for plot only if requested
        pass
    if trajs:
        png = out / "trajectory.png"
        plot_trajectories(result.terrain, trajs, png, title=f"{cfg.name} seed={cfg.master_seed}")
        print(f"Wrote {png}")
    print(f"Bundle: {out}")
    return 0


def _run_seed(payload: tuple) -> dict:
    """Picklable worker for ProcessPoolExecutor."""
    scenario_path, seed, duration = payload
    cfg = load_scenario(scenario_path)
    cfg.master_seed = int(seed)
    cfg.record_telemetry = False
    if duration is not None:
        cfg.duration_s = float(duration)
    t0 = time.perf_counter()
    result = run_episode(cfg)
    elapsed = time.perf_counter() - t0
    return {"seed": seed, "elapsed": elapsed, "metrics": result.metrics}


def _cmd_bench(args: argparse.Namespace) -> int:
    print_validity_envelope()
    scenario = args.scenario
    cfg = load_scenario(scenario)
    cfg.record_telemetry = False
    duration = float(args.duration or cfg.duration_s)
    cfg.duration_s = duration

    # Single-core
    print(f"\n=== Single-core bench: {duration}s episode, N≤64, telemetry OFF ===")
    times = []
    for s in range(3):
        cfg.master_seed = 100 + s
        t0 = time.perf_counter()
        run_episode(cfg)
        times.append(time.perf_counter() - t0)
    mean_t = float(np.mean(times))
    rtf = duration / mean_t
    print(f"Single-core wall mean over 3 seeds: {mean_t:.3f}s  →  {rtf:.1f}× real-time")
    print("Target band (SPEC §1.3): 20×–80× real-time (~1–4 s per 85 s episode).")

    # Multi-core sweep
    n_workers = int(args.workers or os.cpu_count() or 1)
    n_seeds = int(args.seeds)
    print(f"\n=== Multi-core sweep: {n_seeds} seeds × {duration}s, workers={n_workers} (box reports {os.cpu_count()} CPUs) ===")
    payloads = [(scenario, 1000 + i, duration) for i in range(n_seeds)]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_seed, payloads, chunksize=max(1, n_seeds // (n_workers * 2))))
    wall = time.perf_counter() - t0
    print(f"Sweep wall time: {wall:.2f}s for {n_seeds} episodes  ({n_seeds / wall:.1f} eps/s)")
    print("Target (SPEC §1.3): 200 episodes under 60 s on 8 cores with telemetry off.")
    if wall > 60 and n_seeds >= 200 and n_workers >= 8:
        print("NOTE: sweep exceeded 60 s target — see report deviations.")
    elif wall <= 60 and n_seeds >= 200:
        print("Sweep met the <60 s / 200-ep target.")
    red_alive = [r["metrics"]["red_alive"] for r in results]
    print(f"Red-alive distribution: mean={np.mean(red_alive):.2f}  min={np.min(red_alive)}  max={np.max(red_alive)}")
    print("\n(Comparative evidence under the Model Validity Envelope above; not unqualified proof.)")
    return 0


def _cmd_stub(name: str):
    def _fn(args):
        print(f"`sim {name}` is implemented in a later milestone (see SPEC §12).")
        return 0

    return _fn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sim", description="cuas-sim CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run one episode")
    pr.add_argument("scenario", nargs="?", default="scenarios/baseline_m0.yaml")
    pr.add_argument("--seed", type=int, default=None)
    pr.add_argument("--record", action="store_true")
    pr.add_argument("--duration", type=float, default=None)
    pr.add_argument("--out", type=str, default=None)
    pr.set_defaults(func=_cmd_run)

    pb = sub.add_parser("bench", help="Single-core RTF + multi-core seed sweep")
    pb.add_argument("--scenario", default="scenarios/baseline_m0.yaml")
    pb.add_argument("--duration", type=float, default=None)
    pb.add_argument("--seeds", type=int, default=200)
    pb.add_argument("--workers", type=int, default=None)
    pb.set_defaults(func=_cmd_bench)

    for name in ("sweep", "doe", "redteam"):
        sp = sub.add_parser(name, help="(stub) Milestone later")
        sp.set_defaults(func=_cmd_stub(name))

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
