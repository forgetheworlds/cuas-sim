"""Pre-run contract gate (< 2 s): sandbox, import-linter, schema, budget, launch box, invariants (SPEC §6.4).

Rejects a candidate before any sweep if it (a) touched a read-only path, (b) breaks truth isolation /
sandbox import contracts, (c) fails RedStrikePlan schema after binding its tunable placeholders,
(d) exceeds the suite budget / platform cap or launches outside the suite launch box, (e) references an
unregistered policy, unknown target class or unbound/unused tunable, or (f) violates physical invariants.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from cuas_sim.command.schemas import RedStrikePlan

WRITABLE_PREFIXES = ("src/cuas_sim/policies/red_candidates/", "scenarios/candidates/")
READ_ONLY_PATHS = (
    "src/cuas_sim/core",
    "src/cuas_sim/terrain",
    "src/cuas_sim/platforms",
    "src/cuas_sim/systems",
    "src/cuas_sim/command",
    "src/cuas_sim/io",
    "src/cuas_sim/red_team",
    "src/cuas_sim/policies/baselines",
    "scenarios/gauntlet",
    "pyproject.toml",
)
TARGET_KEYS = {"radar", "launcher", "bunker", "defended_asset", "shorad", "jammer", "esm", "eo_ir"}
LIMITS = {
    "speed_mps": (10.0, 60.0),
    "warhead_mass_kg": (0.0, 15.0),
    "z": (600.0, 2500.0),
    "base_rcs_m2": (0.005, 1.0),
    "bounding_radius_m": (0.2, 2.0),
}
MIN_UNIT_COST = {
    "strike": {"AIR_FIXED_WING": 15000.0, "AIR_QUADCOPTER": 5000.0},
    "decoy": {"AIR_FIXED_WING": 3000.0, "AIR_QUADCOPTER": 1500.0},
    "isr": {"AIR_FIXED_WING": 8000.0, "AIR_QUADCOPTER": 3000.0},
}


class ContractViolation(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _lint_imports(repo: Path) -> list[str]:
    try:
        r = subprocess.run(
            [str(repo / ".venv/bin/lint-imports")], cwd=repo, capture_output=True, text=True, timeout=1.5
        )
    except Exception as e:  # pragma: no cover
        return [f"import-linter failed to run: {e}"]
    return [] if r.returncode == 0 else [f"import-linter: {(r.stdout or r.stderr)[-500:]}"]


def _read_only_untouched(repo: Path) -> list[str]:
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain", "--", *READ_ONLY_PATHS],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except Exception as e:  # pragma: no cover
        return [f"git status failed: {e}"]
    dirty = [ln for ln in r.stdout.splitlines() if ln.strip() and "__pycache__" not in ln]
    return [f"read-only path modified: {ln.strip()}" for ln in dirty]


def _manifest(repo: Path) -> list[str]:
    g = repo / "scenarios/gauntlet"
    errs = []
    for line in (g / "MANIFEST.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            if hashlib.sha256((g / name).read_bytes()).hexdigest() != digest:
                errs.append(f"gauntlet {name} sha256 mismatch")
    return errs


def check_candidate(raw: dict, suite: dict | None, name: str = "candidate") -> list[str]:
    import cuas_sim.policies.baselines.tactics  # noqa: F401
    import cuas_sim.policies.red_candidates  # noqa: F401
    from cuas_sim.core.registries import POLICIES
    from cuas_sim.red_team.runner import bind_params, default_params

    errs: list[str] = []
    if not isinstance(raw, dict) or "red" not in raw:
        return [f"{name}: expected mapping with 'red' plan"]
    ranges = raw.get("param_ranges") or {}
    for k, v in ranges.items():
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and float(v[0]) <= float(v[1])):
            errs.append(f"param_ranges[{k}] must be [lo, hi]")
    if errs:
        return errs
    text = yaml.safe_dump(raw["red"])
    for k in ranges:
        if f"${k}" not in text:
            errs.append(f"tunable ${k} declared but never used")
    try:
        red = bind_params(raw["red"], default_params(raw))
    except KeyError as e:
        return errs + [f"{name}: {e}"]
    targets = [p.pop("target", None) for p in red.get("platforms", [])]
    try:
        plan = RedStrikePlan.model_validate(red)
    except ValidationError as e:
        return errs + [f"schema {name}: {e.error_count()} error(s): {str(e)[:300]}"]
    rc = (suite or {}).get("red_constraints", {})
    cap = float(rc.get("budget", plan.budget))
    spent = float(sum(p.unit_cost for p in plan.platforms))
    if spent > cap + 1e-6 or spent > plan.budget + 1e-6:
        errs.append(f"budget exceeded: spent={spent:.0f} > cap={min(cap, plan.budget):.0f}")
    if len(plan.platforms) > int(rc.get("max_platforms", 64)):
        errs.append(f"too many platforms: {len(plan.platforms)}")
    box = rc.get("launch_box")
    for p, tgt in zip(plan.platforms, targets):
        if p.policy not in POLICIES:
            errs.append(f"{p.name}: unregistered policy '{p.policy}'")
        if tgt is not None and str(tgt) not in TARGET_KEYS:
            errs.append(f"{p.name}: unknown target class '{tgt}'")
        if p.role == "strike" and tgt is None and "target_xy" not in p.policy_params:
            errs.append(f"{p.name}: strike needs a target class")
        if "target_xy" in p.policy_params:
            errs.append(f"{p.name}: explicit target_xy forbidden (targets come from noisy intel)")
        for f, (lo, hi) in LIMITS.items():
            v = float(getattr(p, f))
            if not (lo <= v <= hi):
                errs.append(f"invariant {p.name}.{f}={v} outside [{lo}, {hi}]")
        if p.unit_cost < MIN_UNIT_COST[p.role][p.platform]:
            errs.append(
                f"{p.name}: unit_cost {p.unit_cost} below catalogue minimum for {p.role}/{p.platform}"
            )
        if p.role == "strike" and p.warhead_mass_kg > (8.0 if p.platform == "AIR_FIXED_WING" else 2.5):
            errs.append(f"{p.name}: warhead exceeds airframe payload")
        if p.role != "strike" and p.warhead_mass_kg > 0.5:
            errs.append(f"{p.name}: non-strike platform carries a warhead")
        if box and not (box["x"][0] <= p.x <= box["x"][1] and box["y"][0] <= p.y <= box["y"][1]):
            errs.append(f"{p.name}: launch point ({p.x:.0f},{p.y:.0f}) outside launch box {box}")
    # all tunable extremes must also satisfy the box/limits (no out-of-bounds via tuning)
    for corner in ("lo", "hi"):
        params = {k: float(v[0] if corner == "lo" else v[1]) for k, v in ranges.items()}
        try:
            red_c = bind_params(raw["red"], params)
            for p in red_c.get("platforms", []):
                if box and not (
                    box["x"][0] <= float(p["x"]) <= box["x"][1]
                    and box["y"][0] <= float(p["y"]) <= box["y"][1]
                ):
                    errs.append(f"{p['name']}: tunable range can move launch outside box ({corner})")
                sp = float(p.get("speed_mps", 35.0))
                if not (LIMITS["speed_mps"][0] <= sp <= LIMITS["speed_mps"][1]):
                    errs.append(f"{p['name']}: tunable speed range violates limits ({corner})")
        except KeyError:
            pass
    return errs


def run_contract_gate(
    repo: Path | None = None,
    candidate_paths: list[Path] | None = None,
    tier: int = 3,
    skip_lint: bool = False,
    check_git: bool = True,
) -> dict[str, Any]:
    """Return {ok, elapsed_s, errors}. Must complete in < 2 s."""
    t0 = time.perf_counter()
    repo = Path(repo or Path.cwd())
    errors: list[str] = []
    if not skip_lint:
        errors.extend(_lint_imports(repo))
    if check_git:
        errors.extend(_read_only_untouched(repo))
    errors.extend(_manifest(repo))
    suite = yaml.safe_load((repo / f"scenarios/gauntlet/tier{tier}_dev.yaml").read_text())
    cands = candidate_paths or sorted((repo / "scenarios/candidates").glob("*.yaml"))
    for p in cands:
        try:
            raw = yaml.safe_load(Path(p).read_text())
        except Exception as e:
            errors.append(f"YAML parse error {p}: {e}")
            continue
        errors.extend(check_candidate(raw, suite, Path(p).name))
    elapsed = time.perf_counter() - t0
    if elapsed >= 2.0:
        errors.append(f"contract gate exceeded 2 s budget ({elapsed:.3f}s)")
    return {"ok": not errors, "elapsed_s": elapsed, "errors": errors, "n_candidates": len(cands)}
