"""Pydantic v2 schemas for M1 Aleatory & Epistemic DOE studies (SPEC §8.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cuas_sim.command.schemas import RedStrikePlan


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EpistemicRange(_StrictModel):
    """Closed [low, high] epistemic parameter interval."""

    low: float
    high: float

    @model_validator(mode="after")
    def _check_bounds(self) -> EpistemicRange:
        if self.high < self.low:
            raise ValueError(f"EpistemicRange high ({self.high}) < low ({self.low})")
        return self


class EpistemicFactorRanges(_StrictModel):
    """SPEC §8.3 epistemic uncertainty intervals (all notional defaults)."""

    clutter_agl_m: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=90.0, high=210.0)
    )
    notch_mps: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=2.0, high=7.0)
    )
    base_rcs_m2: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=0.03, high=0.14)
    )
    c2_latency_mu: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=-0.75, high=0.15)
    )
    terrain_roughness_m: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=10.0, high=40.0)
    )
    wind_mps: EpistemicRange = Field(
        default_factory=lambda: EpistemicRange(low=0.0, high=12.0)
    )


class TunableParamSpec(_StrictModel):
    """Continuous tactic parameter tuned fairly via Optuna under CRN."""

    name: str
    target: Literal["group_field", "policy_param"] = "policy_param"
    group_names: list[str] = Field(default_factory=list)
    low: float
    high: float
    step: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> TunableParamSpec:
        if self.high < self.low:
            raise ValueError(f"TunableParamSpec {self.name}: high ({self.high}) < low ({self.low})")
        return self


class TacticSpec(_StrictModel):
    """Competing Red tactical doctrine & optional parameter tuning spec."""

    name: str
    policy: str
    red: RedStrikePlan | None = None
    group_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tunable_params: list[TunableParamSpec] = Field(default_factory=list)


class DoeConfig(_StrictModel):
    """Top-level configuration for a coupled Aleatory (CRN) + Epistemic DOE study."""

    name: str = "m1_doe_study"
    description: str = ""
    base_scenario_path: str
    sampling_method: Literal["lhs", "sobol"] = "lhs"
    n_epistemic: int = Field(default=8, ge=1)
    epistemic_seed: int = 101
    epistemic_factors: EpistemicFactorRanges = Field(default_factory=EpistemicFactorRanges)
    base_rcs_mode: Literal["strike_override", "scale"] = "strike_override"
    wind_dir_deg: float = 180.0
    n_aleatory_seeds: int = Field(default=6, ge=1)
    aleatory_seed_start: int = 1000
    tuning_enabled: bool = True
    n_tuning_trials: int = Field(default=10, ge=1)
    n_tuning_seeds: int = Field(default=3, ge=1)
    tuning_seed_start: int = 500
    tuning_blue_order_seed: int = 777
    tune_on_sampled_blue_order: bool = False
    objective_metric: Literal["dal_value_destroyed", "p_penetrate", "cer_neg"] = (
        "dal_value_destroyed"
    )
    n_blue_orders: int = Field(default=4, ge=1)
    blue_order_seed: int = 2026
    blue_order_distribution: dict[str, Any] = Field(default_factory=dict)
    primary_moe: Literal["dal_value_destroyed", "p_penetrate", "cer", "cfit_rate"] = (
        "dal_value_destroyed"
    )
    t_max_override_s: float | None = Field(default=None, gt=0.0)
    viewshed_res_m: float | None = Field(default=None, gt=0.0)
    traversability_res_m: float | None = Field(default=None, gt=0.0)
    tactics: list[TacticSpec] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DoeConfig:
        """Load and strictly validate a DoeConfig from YAML."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def sha256(self) -> str:
        """Deterministic SHA-256 hash over canonical JSON representation."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def resolve_base_scenario_path(self, config_path: str | Path | None = None) -> Path:
        """Resolve base_scenario_path relative to config directory, CWD, or repo root."""
        p = Path(self.base_scenario_path)
        if p.is_absolute() or p.exists():
            return p
        if config_path is not None:
            cand = Path(config_path).resolve().parent / p
            if cand.exists():
                return cand
        # Fallback: walk up from config_path / CWD to find repo root
        for anchor in [Path.cwd(), *(Path(config_path).resolve().parents if config_path else [])]:
            cand = anchor / p
            if cand.exists():
                return cand
        return p
