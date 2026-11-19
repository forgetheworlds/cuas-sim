"""Pre-run contract gate (< 2 s): import-linter, schema, budget, invariants (SPEC §6.4)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from cuas_sim.command.schemas import RedStrikePlan, ScenarioConfig

# Paths the strategy agent may write
WRITABLE_PREFIXES = (
    "src/cuas_sim/policies/red_candidates/",
    "scenarios/candidates/",
)

READ_ONLY_PREFIXES = (
    "src/cuas_sim/core/",
    "src/cuas_sim/terrain/",
    "src/cuas_sim/platforms/",
    "src/cuas_sim/systems/",
    "src/cuas_sim/command/",
    "src/cuas_sim/io/metrics.py",
    "src/cuas_sim/red_team/",
    "scenarios/gauntlet/",
)


class ContractViolation(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _lint_imports(repo: Path) -> list[str]:
    try:
        r = subprocess.run(
            [str(repo / ".venv/bin/lint-imports")],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
    except Exception as e:
        return [f"import-linter failed to run: {e}"]
    if r.returncode != 0:
        return [f"import-linter: {(r.stdout or r.stderr)[:500]}"]
    return []


def _check_candidate_yaml(path: Path, budget_cap: float | None = None) -> list[str]:
    errs: list[str] = []
    try:
        raw = yaml.safe_load(path.read_text())
    except Exception as e:
        return [f"YAML parse error {path}: {e}"]
    if not isinstance(raw, dict):
        return [f"{path}: expected mapping"]
    # Candidate may be a RedStrikePlan fragment or full ScenarioConfig-like
    red = raw.get("red", raw)
    try:
        plan = RedStrikePlan.model_validate(red if "platforms" in red else raw)
    except ValidationError as e:
        return [f"schema {path.name}: {e.error_count()} error(s)"]
    cap = budget_cap if budget_cap is not None else float(plan.budget)
    spent = float(sum(p.unit_cost for p in plan.platforms))
    if spent > cap + 1e-6:
        errs.append(f"budget exceeded: spent={spent:.0f} > cap={cap:.0f}")
    for p in plan.platforms:
        if p.speed_mps < 0 or p.speed_mps > 80:
            errs.append(f"invariant speed_mps out of range for {p.name}: {p.speed_mps}")
        if p.warhead_mass_kg < 0 or p.warhead_mass_kg > 50:
            errs.append(f"invariant warhead_mass_kg out of range for {p.name}")
        if p.z < 0 or p.z > 5000:
            errs.append(f"invariant altitude out of range for {p.name}")
    ranges = raw.get("param_ranges") or red.get("param_ranges") or {}
    for k, v in ranges.items():
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and float(v[0]) <= float(v[1])):
            errs.append(f"param_ranges[{k}] must be [lo, hi]")
    return errs


def run_contract_gate(
    repo: Path | None = None,
    candidate_paths: list[Path] | None = None,
    budget_cap: float | None = None,
    skip_lint: bool = False,
) -> dict[str, Any]:
    """Return {ok, elapsed_s, errors}. Must complete in < 2 s."""
    t0 = time.perf_counter()
    repo = Path(repo or Path.cwd())
    errors: list[str] = []
    if not skip_lint:
        errors.extend(_lint_imports(repo))
    cands = candidate_paths or list((repo / "scenarios/candidates").glob("*.yaml"))
    for p in cands:
        errors.extend(_check_candidate_yaml(p, budget_cap=budget_cap))
    elapsed = time.perf_counter() - t0
    if elapsed >= 2.0:
        errors.append(f"contract gate exceeded 2 s budget ({elapsed:.3f}s)")
    ok = not errors
    return {"ok": ok, "elapsed_s": elapsed, "errors": errors, "n_candidates": len(cands)}
