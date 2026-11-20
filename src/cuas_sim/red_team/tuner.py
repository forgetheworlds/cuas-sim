"""CMA-ES / Optuna CRN continuous parameter tuner for Red candidates (SPEC §6.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import optuna
import yaml


@dataclass(frozen=True)
class TunableRangeSpec:
    """Single tunable parameter specification parsed from candidate YAML."""

    name: str
    low: float
    high: float
    param_type: Literal["float", "int"] = "float"
    step: float | None = None
    default: float | None = None

    def midpoint(self) -> float:
        mid = 0.5 * (self.low + self.high) if self.default is None else float(self.default)
        clamped = min(self.high, max(self.low, mid))
        return float(round(clamped)) if self.param_type == "int" else float(clamped)


@dataclass(frozen=True)
class TuneResult:
    """Result returned by the CRN continuous candidate tuner."""

    best_params: dict[str, float]
    best_dev_score: float
    n_trials: int
    method: str
    history: list[dict[str, Any]] = field(default_factory=list)


def parse_tunable_ranges(candidate_yaml: Path | str | dict[str, Any]) -> list[TunableRangeSpec]:
    """Parse ``tunable_ranges:`` from a candidate YAML file or mapping.

    Supports both compact ``{param_name: [low, high]}`` and structured
    ``{param_name: {low: ..., high: ..., type: "float"|"int", step: ..., default: ...}}``.
    """
    if isinstance(candidate_yaml, dict):
        raw = candidate_yaml
    else:
        loaded = yaml.safe_load(Path(candidate_yaml).read_text(encoding="utf-8"))
        raw = dict(loaded) if isinstance(loaded, dict) else {}

    ranges_raw = raw.get("tunable_ranges")
    if ranges_raw is None and isinstance(raw.get("red"), dict):
        ranges_raw = raw["red"].get("tunable_ranges")
    if not ranges_raw:
        return []

    specs: list[TunableRangeSpec] = []
    if isinstance(ranges_raw, dict):
        for pname, spec in ranges_raw.items():
            name = str(pname)
            if isinstance(spec, (list, tuple)) and len(spec) == 2:
                low, high = float(spec[0]), float(spec[1])
                ptype: Literal["float", "int"] = (
                    "int"
                    if isinstance(spec[0], int) and isinstance(spec[1], int)
                    and not isinstance(spec[0], bool)
                    and not isinstance(spec[1], bool)
                    else "float"
                )
                step_val: float | None = None
                default_val: float | None = None
            elif isinstance(spec, dict):
                low = float(spec.get("low", spec.get("min")))
                high = float(spec.get("high", spec.get("max")))
                raw_type = str(spec.get("type", "float")).lower()
                ptype = "int" if raw_type == "int" else "float"
                step_val = float(spec["step"]) if spec.get("step") is not None else None
                default_val = (
                    float(spec["default"]) if spec.get("default") is not None else None
                )
            else:
                raise ValueError(f"Invalid tunable_ranges entry for '{name}': {spec!r}")

            if high < low:
                raise ValueError(f"Tunable range '{name}': high ({high}) < low ({low})")
            specs.append(
                TunableRangeSpec(
                    name=name,
                    low=low,
                    high=high,
                    param_type=ptype,
                    step=step_val,
                    default=default_val,
                )
            )
    elif isinstance(ranges_raw, list):
        for entry in ranges_raw:
            if not isinstance(entry, dict) or "name" not in entry:
                raise ValueError(f"Invalid tunable_ranges list entry: {entry!r}")
            low = float(entry["low"])
            high = float(entry["high"])
            if high < low:
                raise ValueError(f"Tunable range '{entry['name']}': high ({high}) < low ({low})")
            raw_type = str(entry.get("type", "float")).lower()
            specs.append(
                TunableRangeSpec(
                    name=str(entry["name"]),
                    low=low,
                    high=high,
                    param_type="int" if raw_type == "int" else "float",
                    step=float(entry["step"]) if entry.get("step") is not None else None,
                    default=float(entry["default"]) if entry.get("default") is not None else None,
                )
            )
    else:
        raise ValueError(
            f"tunable_ranges must be a mapping or list, got {type(ranges_raw).__name__}"
        )

    return specs


def _record_eval(
    trial_idx: int,
    params: dict[str, float],
    eval_res: Any,
) -> dict[str, Any]:
    return {
        "trial": int(trial_idx),
        "params": dict(params),
        "dev_score": float(eval_res.suite_score),
        "dal_mean": float(eval_res.dal_mean),
        "p_pen_mean": float(eval_res.p_pen_mean),
        "cer_mean": float(eval_res.cer_mean),
        "cfit_mean": float(eval_res.cfit_mean),
    }


def _tune_optuna(
    specs: list[TunableRangeSpec],
    candidate_path: Path,
    dev_suite: Any,
    n_trials: int,
    seed: int,
    seeds_override: tuple[int, ...] | None,
    base_score: float,
    history: list[dict[str, Any]],
) -> TuneResult:
    from cuas_sim.red_team.gauntlet import evaluate_candidate_on_suite

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def _objective(trial: optuna.Trial) -> float:
        params: dict[str, float] = {}
        for sp in specs:
            if sp.param_type == "int":
                step_int = max(1, int(round(sp.step))) if sp.step is not None else 1
                params[sp.name] = float(
                    trial.suggest_int(
                        sp.name,
                        int(round(sp.low)),
                        int(round(sp.high)),
                        step=step_int,
                    )
                )
            elif sp.step is not None:
                params[sp.name] = float(
                    trial.suggest_float(sp.name, sp.low, sp.high, step=sp.step)
                )
            else:
                params[sp.name] = float(trial.suggest_float(sp.name, sp.low, sp.high))

        res = evaluate_candidate_on_suite(
            dev_suite,
            candidate_path,
            params=params,
            seeds_override=seeds_override,
        )
        history.append(_record_eval(trial.number + 1, params, res))
        return float(res.suite_score)

    study.optimize(_objective, n_trials=int(n_trials), n_jobs=1)
    best_trial = study.best_trial
    best_score = float(best_trial.value)
    if base_score >= best_score:
        return TuneResult(
            best_params={},
            best_dev_score=float(base_score),
            n_trials=int(n_trials),
            method="optuna",
            history=history,
        )
    int_names = {s.name for s in specs if s.param_type == "int"}
    best_params = {
        k: (float(round(v)) if k in int_names else float(v))
        for k, v in best_trial.params.items()
    }
    return TuneResult(
        best_params=best_params,
        best_dev_score=best_score,
        n_trials=int(n_trials),
        method="optuna",
        history=history,
    )


def _tune_cma(
    specs: list[TunableRangeSpec],
    candidate_path: Path,
    dev_suite: Any,
    n_trials: int,
    seed: int,
    seeds_override: tuple[int, ...] | None,
    base_score: float,
    history: list[dict[str, Any]],
) -> TuneResult:
    import cma  # type: ignore[import-untyped]

    from cuas_sim.red_team.gauntlet import evaluate_candidate_on_suite

    x0: list[float] = []
    for sp in specs:
        span = sp.high - sp.low
        if span <= 0.0:
            x0.append(0.5)
        else:
            x0.append(min(1.0, max(0.0, (sp.midpoint() - sp.low) / span)))

    es = cma.CMAEvolutionStrategy(
        x0,
        0.25,
        {
            "seed": int(seed),
            "bounds": [0.0, 1.0],
            "maxfevals": int(n_trials),
            "verbose": -9,
            "verb_log": 0,
        },
    )

    best_score = float(base_score)
    best_params: dict[str, float] = {}
    eval_count = 0

    def _decode(u_vec: Any) -> dict[str, float]:
        out: dict[str, float] = {}
        for idx, sp in enumerate(specs):
            u = min(1.0, max(0.0, float(u_vec[idx])))
            val = sp.low + u * (sp.high - sp.low)
            if sp.param_type == "int":
                val = float(round(val))
            elif sp.step is not None and sp.step > 0.0:
                val = sp.low + round((val - sp.low) / sp.step) * sp.step
                val = min(sp.high, max(sp.low, val))
            out[sp.name] = float(val)
        return out

    while eval_count < int(n_trials) and not es.stop():
        cand_vecs = es.ask()
        if eval_count + len(cand_vecs) > int(n_trials):
            cand_vecs = cand_vecs[: int(n_trials) - eval_count]
        losses: list[float] = []
        used_vecs: list[Any] = []
        for vec in cand_vecs:
            params = _decode(vec)
            res = evaluate_candidate_on_suite(
                dev_suite,
                candidate_path,
                params=params,
                seeds_override=seeds_override,
            )
            eval_count += 1
            history.append(_record_eval(eval_count, params, res))
            score = float(res.suite_score)
            if score > best_score:
                best_score = score
                best_params = dict(params)
            losses.append(-score)
            used_vecs.append(vec)
        if len(used_vecs) == es.popsize:
            es.tell(used_vecs, losses)
        else:
            break

    return TuneResult(
        best_params=best_params,
        best_dev_score=best_score,
        n_trials=eval_count,
        method="cma",
        history=history,
    )


def tune_candidate(
    candidate_yaml: Path | str,
    dev_suite: Any,
    *,
    n_trials: int = 12,
    method: Literal["optuna", "cma", "auto"] = "optuna",
    seed: int = 42,
    seeds_override: tuple[int, ...] | None = None,
) -> TuneResult:
    """Tune a candidate's ``tunable_ranges`` on the Dev Blue Suite using CRN.

    Supports Optuna ``TPESampler(seed=...)`` and ``cma`` CMA-ES (with automatic fallback
    to Optuna if ``cma`` is unavailable or fails).
    """
    from cuas_sim.red_team.gauntlet import evaluate_candidate_on_suite

    cpath = Path(candidate_yaml)
    specs = parse_tunable_ranges(cpath)

    base_res = evaluate_candidate_on_suite(
        dev_suite,
        cpath,
        params=None,
        seeds_override=seeds_override,
    )
    history: list[dict[str, Any]] = [_record_eval(0, {}, base_res)]
    base_score = float(base_res.suite_score)

    if not specs or int(n_trials) <= 0:
        return TuneResult(
            best_params={},
            best_dev_score=base_score,
            n_trials=0,
            method="none",
            history=history,
        )

    use_method = method.lower()
    if use_method == "auto":
        use_method = "cma" if len(specs) >= 2 else "optuna"

    if use_method == "cma":
        try:
            import cma as _cma  # noqa: F401

            return _tune_cma(
                specs,
                cpath,
                dev_suite,
                int(n_trials),
                int(seed),
                seeds_override,
                base_score,
                history,
            )
        except Exception:
            # Clean fallback to Optuna when cma is not installed or incompatible
            pass

    return _tune_optuna(
        specs,
        cpath,
        dev_suite,
        int(n_trials),
        int(seed),
        seeds_override,
        base_score,
        history,
    )


__all__ = [
    "TunableRangeSpec",
    "TuneResult",
    "parse_tunable_ranges",
    "tune_candidate",
]
