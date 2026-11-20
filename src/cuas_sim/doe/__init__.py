"""Aleatory (CRN) & Epistemic (LHS/Sobol) DOE trade-study package (SPEC §8.3–8.4)."""

from cuas_sim.doe.report import (
    build_provenance,
    format_doe_console_summary,
    render_doe_markdown,
    write_doe_bundle,
)
from cuas_sim.doe.runner import DoeStudyResult, run_doe_study
from cuas_sim.doe.sampler import (
    EPISTEMIC_FACTOR_NAMES,
    EpistemicSample,
    ScenarioCompileCache,
    apply_epistemic_sample,
    apply_tactic_to_scenario,
    compile_with_reuse,
    generate_epistemic_samples,
)
from cuas_sim.doe.schemas import (
    DoeConfig,
    EpistemicFactorRanges,
    EpistemicRange,
    TacticSpec,
    TunableParamSpec,
)
from cuas_sim.doe.tuner import TuningResult, tune_all_tactics, tune_tactic_crn

__all__ = [
    "EPISTEMIC_FACTOR_NAMES",
    "DoeConfig",
    "DoeStudyResult",
    "EpistemicFactorRanges",
    "EpistemicRange",
    "EpistemicSample",
    "ScenarioCompileCache",
    "TacticSpec",
    "TunableParamSpec",
    "TuningResult",
    "apply_epistemic_sample",
    "apply_tactic_to_scenario",
    "build_provenance",
    "compile_with_reuse",
    "format_doe_console_summary",
    "generate_epistemic_samples",
    "render_doe_markdown",
    "run_doe_study",
    "tune_all_tactics",
    "tune_tactic_crn",
    "write_doe_bundle",
]
