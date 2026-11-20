"""3-Tier Defense Gauntlet and automated AI red-teaming harness (SPEC §6.3, §6.4)."""

from __future__ import annotations

from typing import Any

from cuas_sim.red_team.aar import compile_aar
from cuas_sim.red_team.runner import (
    CandidateRunSummary,
    ContractGateError,
    ContractGateResult,
    evaluate_and_promote_candidate,
    format_redteam_summary,
    run_pre_contract_gate,
    run_scripted_redteam,
)
from cuas_sim.red_team.tuner import (
    TunableRangeSpec,
    TuneResult,
    parse_tunable_ranges,
    tune_candidate,
)

_GAUNTLET_EXPORTS: frozenset[str] = frozenset(
    {
        "TIER_NAMES",
        "GauntletEvalResult",
        "GauntletSuite",
        "evaluate_candidate_on_suite",
        "load_gauntlet_suite",
        "merge_candidate_plan",
        "verify_gauntlet_seal",
    }
)


def __getattr__(name: str) -> Any:
    if name in _GAUNTLET_EXPORTS:
        from cuas_sim.red_team import gauntlet

        return getattr(gauntlet, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CandidateRunSummary",
    "ContractGateError",
    "ContractGateResult",
    "TIER_NAMES",
    "TunableRangeSpec",
    "TuneResult",
    "compile_aar",
    "evaluate_and_promote_candidate",
    "evaluate_candidate_on_suite",
    "format_redteam_summary",
    "load_gauntlet_suite",
    "merge_candidate_plan",
    "parse_tunable_ranges",
    "run_pre_contract_gate",
    "run_scripted_redteam",
    "tune_candidate",
    "verify_gauntlet_seal",
]
