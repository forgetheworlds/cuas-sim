"""CLI entry point for cuas-sim (`sim run`, `sweep`, `doe`, `redteam`, `bench`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from cuas_sim import __version__
from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE, Scenario
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import compile_scenario


def print_validity_envelope() -> None:
    """Print the mandatory SPEC §8.4 Model Validity Envelope."""
    print("Model Validity Envelope (SPEC §8.4):")
    for line in MODEL_VALIDITY_ENVELOPE:
        print(f"  {line}")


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
    p_run.add_argument("--out", default="runs", help="Output directory root.")

    p_sweep = sub.add_parser("sweep", help="Run a multi-seed Monte-Carlo sweep.")
    p_sweep.add_argument("scenario", help="Path to scenario YAML.")
    p_sweep.add_argument("--episodes", type=int, default=50, help="Number of CRN seeds.")
    p_sweep.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    p_sweep.add_argument("--seed-start", type=int, default=0, help="Starting master seed.")

    p_doe = sub.add_parser("doe", help="Run an Aleatory + Epistemic DOE study.")
    p_doe.add_argument("config", help="Path to DOE YAML configuration.")
    p_doe.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")

    p_red = sub.add_parser("redteam", help="Run the 3-Tier AI Red-Teaming Gauntlet.")
    p_red.add_argument("--agent", default="scripted", help="Agent mode (scripted|strategist).")
    p_red.add_argument("--generations", type=int, default=5, help="Evolution generations.")

    p_bench = sub.add_parser("bench", help="Benchmark single-core and multi-core throughput.")
    p_bench.add_argument("scenario", help="Path to scenario YAML.")
    p_bench.add_argument("--episodes", type=int, default=200, help="Episodes for parallel sweep.")
    p_bench.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        scenario = Scenario.from_yaml(args.scenario)
        compiled = compile_scenario(scenario)
        engine = Engine(compiled, record_telemetry=args.record)
        result = engine.run_episode(master_seed=args.seed)
        print(
            f"Completed '{scenario.name}' (seed={result.master_seed}, "
            f"ticks={result.ticks}, t_end={result.t_end:.2f}s, events={len(result.events)})"
        )
        print_validity_envelope()
        return 0

    print(f"Subcommand '{args.command}' contract registered; full implementation lands in M0+.")
    print_validity_envelope()
    return 0


if __name__ == "__main__":
    sys.exit(main())
