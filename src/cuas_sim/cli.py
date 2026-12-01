"""CLI entry point for cuas-sim (`sim run`, `sweep`, `doe`, `redteam`, `bench`)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Avoid BLAS/Accelerate thread oversubscription across ProcessPoolExecutor workers
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from cuas_sim import __version__
from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE, Scenario
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import CompiledScenario, compile_scenario
from cuas_sim.doe.report import format_doe_console_summary, write_doe_bundle
from cuas_sim.doe.runner import run_doe_study
from cuas_sim.io.diagnostics import plot_episode_diagnostics
from cuas_sim.io.metrics import (
    SCIENTIFIC_FRAMING,
    compute_episode_metrics,
    summarize_sweep,
)
from cuas_sim.io.telemetry import write_run_bundle
from cuas_sim.io.trace import format_entity_trace, format_run_roster
from cuas_sim.red_team.runner import (
    ContractGateError,
    evaluate_and_promote_candidate,
    format_redteam_summary,
    run_scripted_redteam,
)

_WORKER_ENGINE: Engine | None = None


def _init_worker(compiled: CompiledScenario) -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = Engine(compiled, record_telemetry=False)


def _run_worker_seed(seed: int) -> dict[str, Any]:
    if _WORKER_ENGINE is None:
        raise RuntimeError("Worker engine was not initialized")
    res = _WORKER_ENGINE.run_episode(master_seed=seed)
    return dict(res.metrics)


def print_scientific_framing() -> None:
    """Print the mandatory SPEC §1.2 comparative-evidence framing."""
    print(f"Scientific Framing (SPEC §1.2): {SCIENTIFIC_FRAMING}")


def print_validity_envelope() -> None:
    """Print the mandatory SPEC §8.4 Model Validity Envelope."""
    print("Model Validity Envelope (SPEC §8.4):")
    for line in MODEL_VALIDITY_ENVELOPE:
        print(f"  {line}")


def _run_parallel_seeds(
    compiled: CompiledScenario,
    seeds: list[int],
    workers: int,
) -> list[dict[str, Any]]:
    n_workers = max(1, int(workers))
    if n_workers == 1:
        eng = Engine(compiled, record_telemetry=False)
        out: list[dict[str, Any]] = []
        for s in seeds:
            res = eng.run_episode(master_seed=s)
            out.append(compute_episode_metrics(compiled.scenario, res))
        return out

    # Small chunks allow fast P-cores to steal work from slower E-cores on heterogeneous CPUs
    chunksize = max(1, min(3, len(seeds) // (n_workers * 4)))
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(compiled,),
    ) as pool:
        results = list(pool.map(_run_worker_seed, seeds, chunksize=chunksize))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim",
        description="cuas-sim: Engagement-level constructive C-UAS simulator.",
    )
    parser.add_argument("--version", action="version", version=f"cuas-sim {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single simulation episode.")
    p_run.add_argument("scenario", help="Path to scenario YAML.")
    p_run.add_argument("--seed", type=int, default=1, help="Master RNG seed.")
    p_run.add_argument("--record", action="store_true", help="Record 50 Hz telemetry bundle.")
    p_run.add_argument("--plot", action="store_true", help="Render 2D Matplotlib diagnostics.")
    p_run.add_argument("--acmi", action="store_true", help="Also export Tacview replay.acmi.")
    p_run.add_argument("--out", default="runs", help="Output directory root.")

    p_sweep = sub.add_parser("sweep", help="Run a multi-seed Monte-Carlo sweep.")
    p_sweep.add_argument("scenario", help="Path to scenario YAML.")
    p_sweep.add_argument("--episodes", type=int, default=50, help="Number of CRN seeds.")
    p_sweep.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p_sweep.add_argument("--seed-start", type=int, default=0, help="Starting master seed.")

    p_doe = sub.add_parser("doe", help="Run an Aleatory + Epistemic DOE study (M1).")
    p_doe.add_argument("config", help="Path to DOE YAML configuration.")
    p_doe.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p_doe.add_argument(
        "--out",
        default=None,
        help="Output directory for doe_report.md, doe_results.json, and provenance.json.",
    )

    p_red = sub.add_parser("redteam", help="Run the 3-Tier AI Red-Teaming Gauntlet (M2).")
    p_red.add_argument(
        "--agent",
        choices=("scripted", "strategist"),
        default="scripted",
        help="Red-teaming agent mode (scripted|strategist).",
    )
    p_red.add_argument(
        "--tier",
        choices=("tier1", "tier2", "tier3"),
        default="tier3",
        help="Gauntlet tier (tier1|tier2|tier3).",
    )
    p_red.add_argument(
        "--generations",
        type=int,
        default=5,
        help="Evolution generations (scripted).",
    )
    p_red.add_argument(
        "--generation",
        type=int,
        default=None,
        help="Generation number for strategist single-candidate evaluation.",
    )
    p_red.add_argument(
        "--candidate",
        default=None,
        help="Path to candidate YAML (required when --agent strategist).",
    )
    p_red.add_argument("--trials", type=int, default=8, help="CRN tuning trials per generation.")
    p_red.add_argument(
        "--tune-method",
        choices=("optuna", "cma", "auto"),
        default="optuna",
        help="Continuous parameter tuner backend.",
    )
    p_red.add_argument("--seed", type=int, default=42, help="Base RNG/sampler seed.")
    p_red.add_argument(
        "--output-dir",
        default="runs",
        help="Output directory for champion telemetry & AAR.",
    )
    p_red.add_argument(
        "--leaderboard",
        default="leaderboard.jsonl",
        help="Path to append JSONL leaderboard records.",
    )

    p_bench = sub.add_parser("bench", help="Benchmark single-core and multi-core throughput.")
    p_bench.add_argument("scenario", help="Path to scenario YAML.")
    p_bench.add_argument("--episodes", type=int, default=200, help="Episodes for parallel sweep.")
    p_bench.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p_bench.add_argument(
        "--single-episodes",
        type=int,
        default=5,
        help="Episodes for single-core speed benchmark.",
    )

    p_trace = sub.add_parser(
        "trace",
        help="Inspect entity controllers, timeline, and kill-chain events for a recorded run.",
    )
    p_trace.add_argument("run_dir", help="Path to recorded run bundle (e.g. runs/m0_demo_seed1).")
    p_trace.add_argument("--slot", type=int, default=None, help="Entity slot ID to inspect.")
    p_trace.add_argument("--name", default=None, help="Entity name to inspect.")
    p_trace.add_argument(
        "--step-s",
        type=float,
        default=5.0,
        help="Minimum interval in seconds between sampled rows (state changes always printed).",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    scenario = Scenario.from_yaml(args.scenario)
    compiled = compile_scenario(scenario)
    need_telemetry = bool(args.record or args.plot)
    engine = Engine(compiled, record_telemetry=need_telemetry)
    result = engine.run_episode(master_seed=args.seed)
    moes = compute_episode_metrics(scenario, result)

    print(
        f"Completed '{scenario.name}' (seed={result.master_seed}, "
        f"ticks={result.ticks}, t_end={result.t_end:.2f}s, events={len(result.events)})"
    )
    print(
        f"  MOEs: dV_DAL={moes['dal_value_destroyed']:.3f}, "
        f"P_penetrate={moes['p_penetrate']:.3f}, "
        f"CER={moes['cer']:.3f}, "
        f"CFIT_rate={moes['cfit_rate']:.3f}, "
        f"interceptors_launched={moes['interceptors_launched']}, "
        f"red_killed_by_interceptor={moes['red_killed_by_interceptor']}"
    )

    if need_telemetry:
        run_dir = Path(args.out) / f"{scenario.name}_seed{args.seed}"
        write_run_bundle(run_dir, compiled, result, write_acmi=bool(args.acmi))
        print(f"  Telemetry written to: {run_dir}")
        if args.plot:
            plots = plot_episode_diagnostics(run_dir)
            print(f"  Diagnostics plots: {[str(p) for p in plots]}")

    print_scientific_framing()
    print_validity_envelope()
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    scenario = Scenario.from_yaml(args.scenario)
    compiled = compile_scenario(scenario)
    seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.episodes)))

    t0 = time.perf_counter()
    ep_metrics = _run_parallel_seeds(compiled, seeds, workers=int(args.workers))
    elapsed = time.perf_counter() - t0
    summary = summarize_sweep(ep_metrics)

    dv = summary["dal_value_destroyed"]
    pp = summary["p_penetrate_wilson"]
    cer = summary["cer"]
    cfit = summary["cfit_rate_wilson"]

    print(
        f"Sweep '{scenario.name}' ({len(seeds)} episodes, {args.workers} workers, "
        f"telemetry=off) completed in {elapsed:.2f}s ({len(seeds) / max(elapsed, 1e-6):.2f} ep/s):"
    )
    print(f"  dV_DAL (mean, 95% CI):       {dv['mean']:.3f} [{dv['low']:.3f}, {dv['high']:.3f}]")
    print(f"  P_penetrate (Wilson 95% CI): {pp['p']:.3f} [{pp['low']:.3f}, {pp['high']:.3f}]")
    print(f"  CER (mean, 95% CI):          {cer['mean']:.3f} [{cer['low']:.3f}, {cer['high']:.3f}]")
    print(f"  CFIT rate (Wilson 95% CI):   {cfit['p']:.3f} [{cfit['low']:.3f}, {cfit['high']:.3f}]")
    print(
        f"  Interceptors launched/ep:    {summary['interceptors_launched']['mean']:.2f} | "
        f"Red killed by interceptor/ep: {summary['red_killed_by_interceptor']['mean']:.2f}"
    )
    print_scientific_framing()
    print_validity_envelope()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    scenario = Scenario.from_yaml(args.scenario)
    t_comp0 = time.perf_counter()
    compiled = compile_scenario(scenario)
    t_comp = time.perf_counter() - t_comp0

    sim_t = float(scenario.sim.t_max)
    n_steps = round(sim_t / float(scenario.sim.dt))

    # 1. Single-core benchmark (1 warmup + N timed episodes)
    single_engine = Engine(compiled, record_telemetry=False)
    _ = single_engine.run_episode(master_seed=0)
    n_single = max(1, int(args.single_episodes))
    t_s0 = time.perf_counter()
    for s in range(1, n_single + 1):
        single_engine.run_episode(master_seed=s)
    t_single = time.perf_counter() - t_s0
    sec_per_ep = t_single / float(n_single)
    steps_per_s = n_steps / max(sec_per_ep, 1e-9)
    x_realtime = sim_t / max(sec_per_ep, 1e-9)

    # 2. Multi-core sweep benchmark (compiled once, telemetry disabled)
    n_par = max(1, int(args.episodes))
    n_workers = max(1, int(args.workers))
    seeds = list(range(n_par))
    t_p0 = time.perf_counter()
    ep_metrics = _run_parallel_seeds(compiled, seeds, workers=n_workers)
    t_par = time.perf_counter() - t_p0
    summary = summarize_sweep(ep_metrics)

    print(
        f"Benchmark '{scenario.name}' "
        f"(compile={t_comp:.3f}s, {n_steps} steps = {sim_t:.1f}s/ep):"
    )
    print(
        f"  Single-core ({n_single} eps): {sec_per_ep:.3f} s/ep | "
        f"{steps_per_s:,.0f} steps/s | {x_realtime:.1f}x real-time"
    )
    print(
        f"  {n_workers}-core sweep ({n_par} eps, telemetry=off): {t_par:.2f} s wall time | "
        f"{n_par / max(t_par, 1e-9):.2f} ep/s | "
        f"{(n_par * sim_t) / max(t_par, 1e-9):.1f}x aggregate real-time "
        f"[{'PASS <60s' if t_par < 60.0 else 'OVER 60s'}]"
    )
    print(
        f"  Sweep sanity MOEs: dV_DAL={summary['dal_value_destroyed']['mean']:.3f}, "
        f"P_penetrate={summary['p_penetrate_wilson']['p']:.3f}, "
        f"CER={summary['cer']['mean']:.3f}"
    )
    print_scientific_framing()
    print_validity_envelope()
    return 0


def _cmd_doe(args: argparse.Namespace) -> int:
    result = run_doe_study(args.config, workers=int(args.workers))
    out_dir = Path(args.out) if args.out else Path("runs") / f"doe_{result.config.name}"
    written = write_doe_bundle(out_dir, result, repo_dir=Path.cwd())

    print(format_doe_console_summary(result))
    print("")
    print("DOE Artifacts:")
    for label, path in written.items():
        print(f"  {label}: {path}")
    print_scientific_framing()
    print_validity_envelope()
    return 0


def _cmd_redteam(args: argparse.Namespace) -> int:
    try:
        if args.agent == "strategist":
            if not args.candidate:
                print(
                    "Error: --candidate <yaml> is required when --agent strategist.",
                    file=sys.stderr,
                )
                return 2
            gen = int(args.generation) if args.generation is not None else 1
            summary = evaluate_and_promote_candidate(
                Path(args.candidate),
                tier=str(args.tier),
                generation=gen,
                agent="strategist",
                n_trials=int(args.trials),
                tune_method=str(args.tune_method),
                seed=int(args.seed),
                output_dir=Path(args.output_dir),
                leaderboard_path=Path(args.leaderboard),
            )
            print(format_redteam_summary([summary]))
            print(
                f"AAR Diagnostics: hints={summary.aar.get('diagnostics_hints', [])}, "
                f"first_sensors={summary.aar.get('first_detecting_sensor', {}).get('counts', {})}, "
                f"comms_uptime={summary.aar.get('comms_uptime_frac', 1.0):.2f}, "
                f"gnss_drift_max={summary.aar.get('gnss_drift_m', {}).get('max', 0.0):.2f}m"
            )
        else:
            summaries = run_scripted_redteam(
                tier=str(args.tier),
                generations=int(args.generations),
                n_trials=int(args.trials),
                tune_method=str(args.tune_method),
                seed=int(args.seed),
                output_dir=Path(args.output_dir),
                leaderboard_path=Path(args.leaderboard),
            )
            print(format_redteam_summary(summaries))
            if summaries:
                champ = max(summaries, key=lambda s: s.heldout_score)
                print(
                    f"Best Champion: {champ.candidate_id} (Gen {champ.generation}) | "
                    f"heldout_score={champ.heldout_score:.4f}, "
                    f"dV_DAL={champ.heldout_dal_mean:.3f}, "
                    f"leaderboard={champ.leaderboard_path}"
                )
    except ContractGateError as exc:
        print(f"Contract Gate REJECTED candidate: {exc}", file=sys.stderr)
        return 2

    print_scientific_framing()
    print_validity_envelope()
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    if args.slot is None and args.name is None:
        print(format_run_roster(run_dir))
        return 0
    try:
        print(
            format_entity_trace(
                run_dir,
                slot=args.slot,
                name=args.name,
                step_s=float(args.step_s),
            )
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return _cmd_run(args)
    if args.command == "sweep":
        return _cmd_sweep(args)
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "doe":
        return _cmd_doe(args)
    if args.command == "redteam":
        return _cmd_redteam(args)
    if args.command == "trace":
        return _cmd_trace(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
