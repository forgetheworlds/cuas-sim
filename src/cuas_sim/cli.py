"""CLI: `sim run`, `sim bench`, `sim sweep`, `sim doe` (SPEC §10)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.diagnostics import plot_trajectories
from cuas_sim.io.metrics import print_validity_envelope


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_scenario(args.scenario, args.set)
    cfg.master_seed = args.seed if args.seed is not None else cfg.master_seed
    cfg.record_telemetry = bool(args.record)
    if args.duration is not None:
        cfg.duration_s = float(args.duration)
    print_validity_envelope()
    print(
        f"Running {cfg.name} seed={cfg.master_seed} duration={cfg.duration_s}s record={cfg.record_telemetry}"
    )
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
    trajs = {}
    if result.telemetry.enabled and result.telemetry.n > 0:
        for e in np.flatnonzero(result.telemetry.allocated_mask):
            trajs[int(e)] = result.telemetry.xyz[: result.telemetry.n, e, :]
    if trajs:
        png = out / "trajectory.png"
        plot_trajectories(result.terrain, trajs, png, title=f"{cfg.name} seed={cfg.master_seed}")
        print(f"Wrote {png}")
    print(f"Bundle: {out}")
    return 0


SET_HELP = ("override a scenario key before validation (repeatable), e.g. "
            "--set defense_scaling.interceptors_per_threat=1.5 --set defense_scaling.mode=fixed")


def _cmd_inventory(args: argparse.Namespace) -> int:
    from cuas_sim.command.defense_scaling import resolve_defense
    from cuas_sim.terrain.installation import load_installation

    cfg = load_scenario(args.scenario, args.set)
    ds = cfg.defense_scaling
    mode = ds.mode if ds is not None else "fixed"
    if mode == "ratio":
        cfg = resolve_defense(cfg, load_installation(cfg.installation))
        print(json.dumps(cfg.resolved_inventory, indent=1))
    print(f"{cfg.name}: defense_scaling mode={mode}, {len(cfg.red.platforms)} Red platforms")
    rails = cfg.blue.interceptor_rails
    for s in cfg.blue.sites:
        if s.role == "launcher":
            r = s.rails if s.rails is not None else rails
            print(f"  launcher {s.name:14s} ({s.x:7.1f}, {s.y:7.1f})  rails {r}  reserve {s.reserve_rounds or 0}"
                  f"  reload {s.reload_s or 0:.0f} s")
        elif s.role == "shorad":
            ammo = s.ammo if s.ammo is not None else "calibration default"
            print(f"  gun      {s.name:14s} ({s.x:7.1f}, {s.y:7.1f})  ready rounds {ammo}")
        elif s.role == "jammer":
            print(f"  jammer   {s.name:14s} ({s.x:7.1f}, {s.y:7.1f})  {'active' if s.active else 'unmanned'}")
    return 0


def _run_seed(payload: tuple) -> dict:
    scenario_path, seed, duration, *rest = payload
    cfg = load_scenario(scenario_path, rest[0] if rest else None)
    cfg.master_seed = int(seed)
    cfg.record_telemetry = False
    cfg.early_stop = False  # bench measures full-length episodes
    if duration is not None:
        cfg.duration_s = float(duration)
    t0 = time.perf_counter()
    result = run_episode(cfg)
    elapsed = time.perf_counter() - t0
    return {"seed": seed, "elapsed": elapsed, "metrics": result.metrics}


def _cmd_bench(args: argparse.Namespace) -> int:
    print_validity_envelope()
    scenario = args.scenario
    cfg = load_scenario(scenario, args.set)
    cfg.record_telemetry = False
    cfg.early_stop = False  # bench measures full-length episodes
    duration = float(args.duration or cfg.duration_s)
    cfg.duration_s = duration
    print(f"\n=== Single-core bench: {duration}s episode, capacity={cfg.capacity or "auto"}, telemetry OFF ===")
    times = []
    for s in range(3):
        cfg.master_seed = 100 + s
        t0 = time.perf_counter()
        run_episode(cfg)
        times.append(time.perf_counter() - t0)
    mean_t = float(np.mean(times))
    rtf = duration / mean_t
    print(f"Single-core wall mean over 3 seeds: {mean_t:.3f}s  →  {rtf:.1f}× real-time")
    n_workers = int(args.workers or os.cpu_count() or 1)
    n_seeds = int(args.seeds)
    print(f"\n=== Multi-core sweep: {n_seeds} seeds × {duration}s, workers={n_workers} ===")
    payloads = [(scenario, 1000 + i, duration, args.set) for i in range(n_seeds)]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_seed, payloads, chunksize=max(1, n_seeds // (n_workers * 2))))
    wall = time.perf_counter() - t0
    print(f"Sweep wall time: {wall:.2f}s for {n_seeds} episodes  ({n_seeds / wall:.1f} eps/s)")
    red_alive = [r["metrics"]["red_alive"] for r in results]
    print(
        f"Red-alive distribution: mean={np.mean(red_alive):.2f}  min={np.min(red_alive)}  "
        f"max={np.max(red_alive)}"
    )
    print("\n(Comparative evidence under the Model Validity Envelope above; not unqualified proof.)")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    print_validity_envelope()
    cfg = load_scenario(args.scenario, args.set)
    cfg.record_telemetry = False
    if args.duration:
        cfg.duration_s = float(args.duration)
    n_seeds = int(args.seeds)
    workers = int(args.workers or os.cpu_count() or 1)
    out = Path(args.out or f"runs/sweep_{cfg.name}")
    out.mkdir(parents=True, exist_ok=True)
    payloads = [(args.scenario, int(args.seed0) + i, cfg.duration_s, args.set) for i in range(n_seeds)]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_seed, payloads, chunksize=max(1, n_seeds // (workers * 2))))
    wall = time.perf_counter() - t0
    leak = [r["metrics"].get("leaker_rate", 0) for r in results]
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, default=float) for r in results) + "\n")
    summary = {
        "n": n_seeds,
        "wall_s": wall,
        "leaker_mean": float(np.mean(leak)),
        "red_alive_mean": float(np.mean([r["metrics"]["red_alive"] for r in results])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    return 0


def _cmd_doe(args: argparse.Namespace) -> int:
    from cuas_sim.io.doe import run_doe
    from cuas_sim.io.doe_report import write_doe_report

    out = Path(args.out or "runs/m1_doe")
    report = run_doe(
        out,
        n_aleatory=int(args.aleatory),
        n_blue=int(args.blue_orders),
        n_epistemic=int(args.epistemic),
        n_tune_trials=int(args.trials),
        duration_s=float(args.duration),
        workers=int(args.workers or os.cpu_count() or 1),
        seed=int(args.seed),
        n_tune_seeds=int(args.tune_seeds),
    )
    write_doe_report(out, report)
    print(f"\nDOE complete → {out}/REPORT.md")
    return 0


def _cmd_redteam(args: argparse.Namespace) -> int:
    from cuas_sim.red_team.strategy_agent import run_autonomous_loop

    summary = run_autonomous_loop(
        n_generations=int(args.generations),
        out_root=Path(args.out),
        tier=int(args.tier),
        n_tune_trials=int(args.trials),
        n_dev_seeds=int(args.dev_seeds),
        n_dev_eval_seeds=int(args.dev_eval_seeds),
        n_heldout_seeds=int(args.heldout_seeds),
        workers=int(args.workers),
        method=str(args.method),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2, default=float))
    for h in summary["history"]:
        print(
            f"  gen{h['generation']:02d} {h['mutation']:<34s} heldout={h['heldout_score']:.3f} "
            f"dal={h['dal']:.3f} worst={h['worst_blue']:.3f} promoted={h['promoted']}"
        )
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
    pr.add_argument("--set", action="append", default=None, metavar="KEY.PATH=VALUE", help=SET_HELP)
    pr.set_defaults(func=_cmd_run)
    pi = sub.add_parser("inventory", help="Print the Blue inventory a scenario resolves to (defense_scaling)")
    pi.add_argument("scenario")
    pi.add_argument("--set", action="append", default=None, metavar="KEY.PATH=VALUE", help=SET_HELP)
    pi.set_defaults(func=_cmd_inventory)

    pb = sub.add_parser("bench", help="Single-core RTF + multi-core seed sweep")
    pb.add_argument("--scenario", default="scenarios/baseline_m0.yaml")
    pb.add_argument("--duration", type=float, default=None)
    pb.add_argument("--seeds", type=int, default=200)
    pb.add_argument("--workers", type=int, default=None)
    pb.add_argument("--set", action="append", default=None, metavar="KEY.PATH=VALUE", help=SET_HELP)
    pb.set_defaults(func=_cmd_bench)

    ps = sub.add_parser("sweep", help="Multi-seed sweep with CRN-friendly seed grid")
    ps.add_argument("scenario", nargs="?", default="scenarios/baseline_m0.yaml")
    ps.add_argument("--seeds", type=int, default=50)
    ps.add_argument("--seed0", type=int, default=0)
    ps.add_argument("--duration", type=float, default=None)
    ps.add_argument("--workers", type=int, default=None)
    ps.add_argument("--out", type=str, default=None)
    ps.add_argument("--set", action="append", default=None, metavar="KEY.PATH=VALUE", help=SET_HELP)
    ps.set_defaults(func=_cmd_sweep)

    pd = sub.add_parser("doe", help="Aleatory+Epistemic DOE trade study (M1 gate)")
    pd.add_argument("--out", type=str, default="runs/m1_doe")
    pd.add_argument("--aleatory", type=int, default=40)
    pd.add_argument("--blue-orders", type=int, default=5)
    pd.add_argument("--epistemic", type=int, default=16)
    pd.add_argument("--trials", type=int, default=12)
    pd.add_argument("--tune-seeds", type=int, default=8)
    pd.add_argument("--duration", type=float, default=120.0)
    pd.add_argument("--workers", type=int, default=None)
    pd.add_argument("--seed", type=int, default=42)
    pd.set_defaults(func=_cmd_doe)

    prt = sub.add_parser("redteam", help="M2 gauntlet red-teaming loop")
    prt.add_argument("--out", type=str, default="runs/m2_gauntlet")
    prt.add_argument("--generations", type=int, default=6)
    prt.add_argument("--tier", type=int, default=3)
    prt.add_argument("--trials", type=int, default=10)
    prt.add_argument("--dev-seeds", type=int, default=3)
    prt.add_argument("--dev-eval-seeds", type=int, default=6)
    prt.add_argument("--heldout-seeds", type=int, default=12)
    prt.add_argument("--workers", type=int, default=8)
    prt.add_argument("--method", type=str, default="optuna", choices=["optuna", "cma"])
    prt.set_defaults(func=_cmd_redteam)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
