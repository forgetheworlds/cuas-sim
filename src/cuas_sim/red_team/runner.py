"""Red-teaming contract gate, promotion pipeline, and scripted mutation loop (SPEC §6.4)."""

from __future__ import annotations

import ast
import contextlib
import importlib
import io
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

import cuas_sim.policies  # noqa: F401
from cuas_sim.command.schemas import (
    MODEL_VALIDITY_ENVELOPE,
    RedStrikePlan,
    Scenario,
    UnitCostTable,
    validate_red_budget,
)
from cuas_sim.core.registries import get_policy
from cuas_sim.core.state import MAX_SLOTS
from cuas_sim.io.metrics import SCIENTIFIC_FRAMING
from cuas_sim.red_team.aar import compile_aar
from cuas_sim.red_team.tuner import TuneResult, parse_tunable_ranges, tune_candidate

_FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "cuas_sim.core.state",
    "cuas_sim.core.engine",
    "cuas_sim.red_team",
    "cuas_sim.command.blue_fire_control",
    "subprocess",
)

_FORBIDDEN_PARENT_IMPORTS: dict[str, set[str]] = {
    "cuas_sim.core": {"state", "engine"},
    "cuas_sim": {"red_team"},
    "cuas_sim.command": {"blue_fire_control"},
}

_FORBIDDEN_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "__import__"})
_FORBIDDEN_OS_CALLS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnlp",
        "spawnv",
        "spawnvp",
        "execl",
        "execv",
        "remove",
        "unlink",
    }
)
_WRITE_METHODS: frozenset[str] = frozenset(
    {"write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace"}
)
_ALLOWED_WRITE_PREFIXES: tuple[str, ...] = (
    "policies/red_candidates",
    "src/cuas_sim/policies/red_candidates",
    "scenarios/candidates",
)

_CANDIDATE_META_KEYS: frozenset[str] = frozenset(
    {
        "tunable_ranges",
        "candidate_id",
        "generation",
        "parent_id",
        "strategy_notes",
        "base_tier",
        "policy_module",
    }
)


class ContractGateError(ValueError):
    """Raised when a Red candidate fails the pre-run <2 s contract gate."""


@dataclass(frozen=True)
class ContractGateResult:
    """Result of the pre-run <2 s truth-isolation, sandbox, schema, and budget gate."""

    passed: bool
    elapsed_s: float
    errors: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    red_cost: float = 0.0
    budget_cap: float | None = None


@dataclass(frozen=True)
class CandidateRunSummary:
    """Summary of a gated, tuned, and held-out evaluated Red candidate."""

    candidate_id: str
    generation: int
    agent: str
    tier: str
    gate: ContractGateResult
    tune_result: TuneResult
    dev_score: float
    dev_dal_ci95: tuple[float, float]
    heldout_score: float
    heldout_dal_mean: float
    heldout_dal_ci95: tuple[float, float]
    heldout_p_pen_mean: float
    heldout_cer_mean: float
    worst_case_blue_dal: float
    worst_case_blue_score: float
    promoted: bool
    aar_path: Path
    replay_dir: Path
    leaderboard_path: Path
    gauntlet_manifest_sha256: str
    aar: dict[str, Any] = field(default_factory=dict)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _is_allowed_write_target(literal: str | None) -> bool:
    if not literal:
        return False
    norm = literal.replace("\\", "/").lstrip("./")
    return any(norm.startswith(p) for p in _ALLOWED_WRITE_PREFIXES)


def _check_ast_sandbox(py_path: Path) -> list[str]:
    """Static AST sandbox check for Red candidate policy modules."""
    errors: list[str] = []
    try:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
    except Exception as exc:
        return [f"AST parse error in {py_path}: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if any(mod == f or mod.startswith(f"{f}.") for f in _FORBIDDEN_IMPORTS):
                    errors.append(f"{py_path}:{node.lineno}: forbidden import '{mod}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == f or mod.startswith(f"{f}.") for f in _FORBIDDEN_IMPORTS):
                errors.append(f"{py_path}:{node.lineno}: forbidden import from '{mod}'")
            elif mod in _FORBIDDEN_PARENT_IMPORTS:
                bad_names = _FORBIDDEN_PARENT_IMPORTS[mod]
                for alias in node.names:
                    if alias.name in bad_names:
                        errors.append(
                            f"{py_path}:{node.lineno}: forbidden import '{mod}.{alias.name}'"
                        )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn in _FORBIDDEN_BUILTINS:
                    errors.append(f"{py_path}:{node.lineno}: forbidden builtin call '{fn}'")
                elif fn == "open":
                    mode_val: str | None = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode_val = str(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode_val = str(kw.value.value)
                    if mode_val and any(ch in mode_val for ch in ("w", "a", "x", "+")):
                        target_lit = (
                            str(node.args[0].value)
                            if node.args and isinstance(node.args[0], ast.Constant)
                            else None
                        )
                        if not _is_allowed_write_target(target_lit):
                            errors.append(
                                f"{py_path}:{node.lineno}: "
                                "forbidden file write outside candidate dirs"
                            )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and attr in _FORBIDDEN_OS_CALLS
                ):
                    errors.append(f"{py_path}:{node.lineno}: forbidden os.{attr} call")
                elif (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                ):
                    errors.append(f"{py_path}:{node.lineno}: forbidden subprocess.{attr} call")
                elif attr in _WRITE_METHODS:
                    target_lit = (
                        str(node.func.value.args[0].value)
                        if isinstance(node.func.value, ast.Call)
                        and node.func.value.args
                        and isinstance(node.func.value.args[0], ast.Constant)
                        else None
                    )
                    if not _is_allowed_write_target(target_lit):
                        errors.append(
                            f"{py_path}:{node.lineno}: forbidden filesystem mutation '.{attr}()'"
                        )
    return errors


def _run_import_linter_check(repo_dir: Path) -> tuple[bool, str | None]:
    """Run import-linter truth-isolation contract check fast in-process."""
    pyproject_path = repo_dir / "pyproject.toml"
    if not pyproject_path.exists():
        return False, f"Missing pyproject.toml at {pyproject_path}"

    old_cwd = Path.cwd()
    buf = io.StringIO()
    try:
        from importlinter import cli as il_cli  # type: ignore[import-untyped]

        os.chdir(repo_dir)
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = il_cli.lint_imports(config_filename=str(pyproject_path), no_logo=True)
        if int(rc) != 0:
            msg = buf.getvalue().strip() or "import-linter contract broken"
            return False, f"import-linter truth-isolation check failed: {msg}"
        return True, None
    except Exception as exc:
        return False, f"import-linter execution error: {exc}"
    finally:
        os.chdir(old_cwd)


def _validate_physics_invariants(
    plan: RedStrikePlan,
    ranges_raw: Any,
    terrain_bounds: tuple[float, float, float, float] | None = None,
) -> list[str]:
    """Validate Red group physics, speed envelopes, warhead, waypoint, and slot invariants."""
    errors: list[str] = []
    xmin, xmax, ymin, ymax = (
        terrain_bounds if terrain_bounds is not None else (-10000.0, 10000.0, -10000.0, 10000.0)
    )

    total_red_entities = 0
    for grp in plan.groups:
        total_red_entities += int(grp.count)

        # Policy must be registered (or discoverable under red_candidates)
        try:
            get_policy(grp.policy)
        except KeyError:
            errors.append(f"Group '{grp.name}': unknown/unregistered policy '{grp.policy}'")

        # Speed envelope per platform
        spd = float(grp.speed_mps)
        if not math.isfinite(spd):
            errors.append(f"Group '{grp.name}': non-finite speed_mps")
        elif grp.platform == "AIR_FIXED_WING" and not (10.0 <= spd <= 120.0):
            errors.append(
                f"Group '{grp.name}': AIR_FIXED_WING speed_mps={spd} outside [10.0, 120.0]"
            )
        elif grp.platform == "AIR_QUADCOPTER" and not (1.0 <= spd <= 50.0):
            errors.append(
                f"Group '{grp.name}': AIR_QUADCOPTER speed_mps={spd} outside [1.0, 50.0]"
            )
        elif grp.platform in {"GROUND_WHEELED", "GROUND_TRACKED"} and not (0.5 <= spd <= 35.0):
            errors.append(
                f"Group '{grp.name}': {grp.platform} speed_mps={spd} outside [0.5, 35.0]"
            )

        # Warhead mass invariants
        wh = float(grp.warhead_mass_kg)
        if not math.isfinite(wh) or wh < 0.0 or wh > 50.0:
            errors.append(f"Group '{grp.name}': warhead_mass_kg={wh} outside [0.0, 50.0]")
        if grp.role in {"DECOY", "ISR", "RELAY"} and wh > 0.0:
            errors.append(
                f"Group '{grp.name}': non-strike role '{grp.role}' has warhead_mass_kg={wh}"
            )

        # Altitude invariants
        alt = float(grp.start_alt_m)
        if not math.isfinite(alt) or alt > 4000.0 or (grp.alt_mode == "AGL" and alt < 5.0):
            errors.append(
                f"Group '{grp.name}': start_alt_m={alt} ({grp.alt_mode}) violates altitude bounds"
            )

        # RCS & radius bounds
        if not (1e-4 <= float(grp.base_rcs_m2) <= 10.0):
            errors.append(f"Group '{grp.name}': base_rcs_m2={grp.base_rcs_m2} outside [1e-4, 10.0]")
        if not (0.05 <= float(grp.bounding_radius_m) <= 10.0):
            errors.append(
                f"Group '{grp.name}': "
                f"bounding_radius_m={grp.bounding_radius_m} outside [0.05, 10.0]"
            )

        # Start & waypoint bounds
        pts = [grp.start_xy_m, *grp.waypoints_xy_m]
        for px, py in pts:
            if not (math.isfinite(px) and math.isfinite(py)):
                errors.append(f"Group '{grp.name}': non-finite coordinate ({px}, {py})")
            elif not (
                xmin - 1000.0 <= px <= xmax + 1000.0 and ymin - 1000.0 <= py <= ymax + 1000.0
            ):
                errors.append(
                    f"Group '{grp.name}': waypoint ({px}, {py}) outside terrain bounds"
                )

    if total_red_entities > MAX_SLOTS - 12:
        errors.append(
            f"Total Red entity count {total_red_entities} leaves insufficient slots "
            f"in MAX_SLOTS={MAX_SLOTS}"
        )

    if ranges_raw is not None:
        try:
            specs = parse_tunable_ranges({"tunable_ranges": ranges_raw})
            for sp in specs:
                if not (math.isfinite(sp.low) and math.isfinite(sp.high)):
                    errors.append(f"Tunable range '{sp.name}' has non-finite bounds")
                if "speed" in sp.name and (sp.low <= 0.0 or sp.high > 120.0):
                    errors.append(f"Tunable speed '{sp.name}' [{sp.low}, {sp.high}] out of bounds")
                if "alt" in sp.name and (sp.low < 5.0 or sp.high > 4000.0):
                    errors.append(
                        f"Tunable altitude '{sp.name}' [{sp.low}, {sp.high}] out of bounds"
                    )
                if "delay" in sp.name and sp.low < 0.0:
                    errors.append(f"Tunable delay '{sp.name}' has negative lower bound {sp.low}")
        except Exception as exc:
            errors.append(f"Invalid tunable_ranges: {exc}")

    return errors


def run_pre_contract_gate(
    candidate_yaml: Path | str,
    candidate_policy_paths: list[Path] | None = None,
    budget_cap: float | None = None,
) -> ContractGateResult:
    """Execute the <2 s pre-run contract gate on a Red candidate plan and policy modules."""
    from cuas_sim.red_team.gauntlet import verify_gauntlet_seal

    t0 = time.perf_counter()
    repo_dir = _repo_root()
    errors: list[str] = []
    checks: dict[str, bool] = {
        "gauntlet_seal": False,
        "ast_sandbox": False,
        "import_linter": False,
        "schema_budget_physics": False,
    }

    # 1. Gauntlet seal check
    seal_ok, seal_msgs = verify_gauntlet_seal()
    checks["gauntlet_seal"] = bool(seal_ok)
    if not seal_ok:
        errors.extend(f"Gauntlet seal violation: {m}" for m in seal_msgs)

    # 2. AST sandbox check across policies/red_candidates/ and any specified paths
    cand_dir = repo_dir / "src" / "cuas_sim" / "policies" / "red_candidates"
    py_files: list[Path] = []
    if cand_dir.exists():
        py_files.extend(sorted(p for p in cand_dir.rglob("*.py") if "__pycache__" not in p.parts))
    if candidate_policy_paths:
        for p in candidate_policy_paths:
            pp = Path(p)
            if pp not in py_files:
                py_files.append(pp)

    ast_errors: list[str] = []
    for py_file in py_files:
        if py_file.exists():
            ast_errors.extend(_check_ast_sandbox(py_file))
        else:
            ast_errors.append(f"Specified candidate policy file does not exist: {py_file}")
    checks["ast_sandbox"] = len(ast_errors) == 0
    errors.extend(ast_errors)

    # 3. import-linter truth isolation check
    il_ok, il_err = _run_import_linter_check(repo_dir)
    checks["import_linter"] = bool(il_ok)
    if not il_ok and il_err:
        errors.append(il_err)

    # 4. Candidate YAML schema, Red budget cap, and physics invariants
    red_cost = 0.0
    schema_errors: list[str] = []
    cpath = Path(candidate_yaml)
    if not cpath.exists():
        schema_errors.append(f"Candidate YAML does not exist: {cpath}")
    else:
        try:
            raw = yaml.safe_load(cpath.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Candidate YAML root must be a mapping")

            costs = (
                UnitCostTable.model_validate(raw["costs"])
                if "costs" in raw
                else UnitCostTable()
            )
            terrain_bounds: tuple[float, float, float, float] | None = None

            # Safely import candidate policy modules only after AST sandbox passed
            if checks["ast_sandbox"] and "policy_module" in raw and raw["policy_module"]:
                from cuas_sim.red_team.gauntlet import _normalize_candidate_module_name

                mod_specs = raw["policy_module"]
                if isinstance(mod_specs, str):
                    mod_specs = [mod_specs]
                for entry in mod_specs:
                    mod_name = _normalize_candidate_module_name(str(entry))
                    importlib.import_module(mod_name)

            if "blue" in raw:
                sc_dict = {k: v for k, v in raw.items() if k not in _CANDIDATE_META_KEYS}
                scenario = Scenario.model_validate(sc_dict)
                plan = scenario.red
                costs = scenario.costs
                terrain_bounds = scenario.terrain.bounds_xy_m
            elif "red" in raw:
                allowed_top = {"name", "description", "red", "costs"} | _CANDIDATE_META_KEYS
                unknown_top = set(raw.keys()) - allowed_top
                if unknown_top:
                    raise ValueError(f"Unexpected top-level candidate keys: {sorted(unknown_top)}")
                plan = RedStrikePlan.model_validate(raw["red"])
            else:
                # Direct RedStrikePlan keys at top level (ignoring candidate metadata)
                red_keys = set(RedStrikePlan.model_fields.keys())
                allowed_direct = red_keys | {"name", "description"} | _CANDIDATE_META_KEYS
                unknown_top = set(raw.keys()) - allowed_direct
                if unknown_top:
                    raise ValueError(f"Unexpected top-level candidate keys: {sorted(unknown_top)}")
                plan_dict = {k: v for k, v in raw.items() if k in red_keys}
                plan = RedStrikePlan.model_validate(plan_dict)

            red_cost = validate_red_budget(plan, costs)
            if budget_cap is not None and red_cost > float(budget_cap) + 1e-9:
                schema_errors.append(
                    f"Red cost {red_cost:.2f} exceeds gauntlet budget_cap {float(budget_cap):.2f}"
                )

            schema_errors.extend(
                _validate_physics_invariants(plan, raw.get("tunable_ranges"), terrain_bounds)
            )
        except Exception as exc:
            schema_errors.append(f"Candidate schema/budget/physics validation failed: {exc}")

    checks["schema_budget_physics"] = len(schema_errors) == 0
    errors.extend(schema_errors)

    elapsed_s = time.perf_counter() - t0
    return ContractGateResult(
        passed=len(errors) == 0,
        elapsed_s=elapsed_s,
        errors=errors,
        checks=checks,
        red_cost=red_cost,
        budget_cap=budget_cap,
    )


def _best_prior_score(leaderboard_path: Path, tier: str) -> float | None:
    if not leaderboard_path.exists():
        return None
    best: float | None = None
    with leaderboard_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if rec.get("tier") == tier and rec.get("heldout_score") is not None:
                val = float(rec["heldout_score"])
                if best is None or val > best:
                    best = val
    return best


def evaluate_and_promote_candidate(
    candidate_yaml: Path | str,
    *,
    tier: str = "tier3",
    generation: int = 1,
    agent: str = "strategist",
    candidate_id: str | None = None,
    n_trials: int = 8,
    tune_method: str = "optuna",
    seed: int = 42,
    output_dir: Path | str = Path("runs"),
    leaderboard_path: Path | str = Path("leaderboard.jsonl"),
    candidate_policy_paths: list[Path] | None = None,
    seeds_override: tuple[int, ...] | None = None,
    prior_best_score: float | None = None,
    use_leaderboard_prior: bool = True,
) -> CandidateRunSummary:
    """Gate, CRN-tune on Dev, evaluate on Held-Out Boss, compile AAR, and log leaderboard."""
    from cuas_sim.red_team.gauntlet import evaluate_candidate_on_suite, load_gauntlet_suite

    cpath = Path(candidate_yaml)
    cid = candidate_id or cpath.stem
    out_root = Path(output_dir)
    lb_path = Path(leaderboard_path)
    repo_dir = _repo_root()

    dev_suite = load_gauntlet_suite(tier=tier, split="dev")
    gate = run_pre_contract_gate(
        cpath,
        candidate_policy_paths=candidate_policy_paths,
        budget_cap=float(dev_suite.budget_cap),
    )
    if not gate.passed:
        raise ContractGateError(
            f"Pre-run contract gate rejected '{cpath}' ({gate.elapsed_s:.3f}s): "
            + "; ".join(gate.errors)
        )

    tune_res = tune_candidate(
        cpath,
        dev_suite,
        n_trials=int(n_trials),
        method=tune_method,  # type: ignore[arg-type]
        seed=int(seed),
        seeds_override=seeds_override,
    )

    dev_eval = evaluate_candidate_on_suite(
        dev_suite,
        cpath,
        params=tune_res.best_params or None,
        seeds_override=seeds_override,
    )

    heldout_suite = load_gauntlet_suite(tier=tier, split="heldout")
    replay_dir = out_root / f"redteam_{cid}_gen{int(generation)}"
    heldout_eval = evaluate_candidate_on_suite(
        heldout_suite,
        cpath,
        params=tune_res.best_params or None,
        seeds_override=seeds_override,
        record_champion_dir=replay_dir,
    )

    champion_dir = (
        Path(heldout_eval.champion_run_dir)
        if heldout_eval.champion_run_dir is not None
        else replay_dir
    )
    aar = compile_aar(champion_dir)
    aar_path = champion_dir / "aar.json"

    ref_best = prior_best_score
    if ref_best is None and use_leaderboard_prior:
        ref_best = _best_prior_score(lb_path, tier)
    promoted = (ref_best is None) or (float(heldout_eval.suite_score) > float(ref_best) + 1e-9)

    record = {
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "generation": int(generation),
        "candidate_id": cid,
        "agent": agent,
        "tier": tier,
        "dev_score": float(dev_eval.suite_score),
        "dev_dal_ci95": [float(dev_eval.dal_ci95[0]), float(dev_eval.dal_ci95[1])],
        "heldout_score": float(heldout_eval.suite_score),
        "heldout_dal_mean": float(heldout_eval.dal_mean),
        "heldout_dal_ci95": [float(heldout_eval.dal_ci95[0]), float(heldout_eval.dal_ci95[1])],
        "heldout_p_pen_mean": float(heldout_eval.p_pen_mean),
        "heldout_cer_mean": float(heldout_eval.cer_mean),
        "worst_case_blue_dal": float(heldout_eval.worst_case_blue_dal),
        "worst_case_blue_score": float(heldout_eval.worst_case_blue_score),
        "tuned_params": {k: float(v) for k, v in tune_res.best_params.items()},
        "git_sha": _git_sha(repo_dir),
        "gauntlet_manifest_sha256": str(heldout_eval.manifest_sha256),
        "aar_path": str(aar_path),
        "replay_dir": str(champion_dir),
        "promoted": bool(promoted),
    }

    lb_path.parent.mkdir(parents=True, exist_ok=True)
    with lb_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=False) + "\n")

    return CandidateRunSummary(
        candidate_id=cid,
        generation=int(generation),
        agent=agent,
        tier=tier,
        gate=gate,
        tune_result=tune_res,
        dev_score=float(dev_eval.suite_score),
        dev_dal_ci95=(float(dev_eval.dal_ci95[0]), float(dev_eval.dal_ci95[1])),
        heldout_score=float(heldout_eval.suite_score),
        heldout_dal_mean=float(heldout_eval.dal_mean),
        heldout_dal_ci95=(float(heldout_eval.dal_ci95[0]), float(heldout_eval.dal_ci95[1])),
        heldout_p_pen_mean=float(heldout_eval.p_pen_mean),
        heldout_cer_mean=float(heldout_eval.cer_mean),
        worst_case_blue_dal=float(heldout_eval.worst_case_blue_dal),
        worst_case_blue_score=float(heldout_eval.worst_case_blue_score),
        promoted=bool(promoted),
        aar_path=aar_path,
        replay_dir=champion_dir,
        leaderboard_path=lb_path,
        gauntlet_manifest_sha256=str(heldout_eval.manifest_sha256),
        aar=aar,
    )


def _group_cost(group: dict[str, Any], costs: UnitCostTable) -> float:
    if group.get("unit_cost") is not None:
        return float(group["unit_cost"])
    if group.get("role") == "DECOY":
        return float(costs.decoy)
    if group.get("platform") == "AIR_QUADCOPTER":
        return float(costs.quadcopter)
    return float(costs.fixed_wing)


def _fit_groups_to_budget(
    groups: list[dict[str, Any]],
    budget_cap: float,
    costs: UnitCostTable,
) -> list[dict[str, Any]]:
    """Trim group counts gracefully (non-empty) so total Red cost stays <= budget_cap."""
    total = sum(_group_cost(g, costs) * int(g["count"]) for g in groups)
    if total <= budget_cap + 1e-9:
        return groups

    # Trim largest/secondary groups down to count=1 first, then drop optional decoy/auxiliary groups
    out = [dict(g) for g in groups]
    for _ in range(64):
        total = sum(_group_cost(g, costs) * int(g["count"]) for g in out)
        if total <= budget_cap + 1e-9:
            break
        # Prefer trimming groups with count > 1
        reducible = [g for g in out if int(g["count"]) > 1]
        if reducible:
            reducible.sort(key=lambda g: _group_cost(g, costs) * int(g["count"]), reverse=True)
            reducible[0]["count"] = int(reducible[0]["count"]) - 1
        elif len(out) > 1:
            out.pop()
        else:
            break
    return out


def _baseline_candidate_dict(base_scenario: Scenario, budget_cap: float) -> dict[str, Any]:
    """Generation 1 naive baseline: single-axis medium-altitude RF-emitting waypoint strike."""
    costs = base_scenario.costs
    fw_count = max(2, min(4, int((budget_cap * 0.45) // max(float(costs.fixed_wing), 1.0))))
    target_xy = (700.0, 0.0)
    target_name: str | None = None
    if base_scenario.blue.sites:
        best_site = max(base_scenario.blue.sites, key=lambda s: float(s.dal_weight))
        target_xy = (float(best_site.pos_xy_m[0]), float(best_site.pos_xy_m[1]))
        target_name = best_site.name

    groups = _fit_groups_to_budget(
        [
            {
                "name": "baseline_direct",
                "count": fw_count,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.waypoint_strike",
                "start_xy_m": [-1150.0, 0.0],
                "start_alt_m": 180.0,
                "alt_mode": "AGL",
                "speed_mps": 40.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-350.0, 0.0], [target_xy[0], target_xy[1]]],
                "warhead_mass_kg": 10.0,
                "base_rcs_m2": 0.10,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": True,
                "policy_params": {
                    "target_site": target_name,
                    "dive_range_m": 400.0,
                    "dive_speed_mps": 54.0,
                },
            }
        ],
        budget_cap,
        costs,
    )
    return {
        "candidate_id": "scripted_gen1_baseline",
        "generation": 1,
        "description": "Generation 1 naive single-axis RF-emitting direct strike baseline.",
        "red": {
            "budget_limit": float(budget_cap),
            "intel_sigma_m": float(base_scenario.red.intel_sigma_m),
            "groups": groups,
        },
        "tunable_ranges": {
            "dive_range_m": [280.0, 650.0],
            "dive_speed_mps": [48.0, 66.0],
        },
    }


def _mutate_candidate_from_aar(
    prev_aar: dict[str, Any],
    generation: int,
    base_scenario: Scenario,
    budget_cap: float,
    tried_archetypes: set[str],
) -> tuple[str, dict[str, Any]]:
    """Propose a structural tactical mutation guided by ``aar.json`` diagnostics."""
    costs = base_scenario.costs
    hints = set(prev_aar.get("diagnostics_hints", []))
    loss_frac = prev_aar.get("loss_breakdown", {}).get("fractions", {})
    sensor_frac = prev_aar.get("first_detecting_sensor", {}).get("fractions", {})
    drift_max = float(prev_aar.get("gnss_drift_m", {}).get("max", 0.0))

    sites_sorted = sorted(
        base_scenario.blue.sites,
        key=lambda s: float(s.dal_weight),
        reverse=True,
    )
    primary_site = sites_sorted[0] if sites_sorted else None
    secondary_site = sites_sorted[1] if len(sites_sorted) > 1 else primary_site
    primary_name = primary_site.name if primary_site is not None else None
    secondary_name = secondary_site.name if secondary_site is not None else None
    primary_xy = (
        (float(primary_site.pos_xy_m[0]), float(primary_site.pos_xy_m[1]))
        if primary_site is not None
        else (700.0, 0.0)
    )
    secondary_xy = (
        (float(secondary_site.pos_xy_m[0]), float(secondary_site.pos_xy_m[1]))
        if secondary_site is not None
        else primary_xy
    )

    # Select next untried structural archetype driven by AAR diagnostics
    if (
        ("HIGH_INTERCEPTOR_LOSS" in hints or float(loss_frac.get("INTERCEPTOR", 0.0)) > 0.15)
        and "decoy_bait_split" not in tried_archetypes
    ):
        archetype = "decoy_bait_split"
    elif (
        ("HIGH_SHORAD_LOSS" in hints or float(loss_frac.get("SHORAD", 0.0)) > 0.15)
        and "high_dive_standoff" not in tried_archetypes
    ):
        archetype = "high_dive_standoff"
    elif (
        ("EARLY_ESM_DETECTION" in hints or float(sensor_frac.get("PASSIVE_ESM", 0.0)) > 0.15)
        and "emcon_flank_noe" not in tried_archetypes
    ):
        archetype = "emcon_flank_noe"
    elif (
        ("HIGH_GNSS_DRIFT" in hints or drift_max > 4.0 or "HIGH_CFIT_LOSS" in hints)
        and "wide_flank_saturation" not in tried_archetypes
    ):
        archetype = "wide_flank_saturation"
    else:
        for cand_arch in (
            "high_dive_standoff",
            "decoy_bait_split",
            "emcon_flank_noe",
            "wide_flank_saturation",
            "combined_decoy_highdive_noe",
            "multi_wave_saturation",
        ):
            if cand_arch not in tried_archetypes:
                archetype = cand_arch
                break
        else:
            archetype = f"combined_wave_g{generation}"

    tried_archetypes.add(archetype)

    if archetype == "high_dive_standoff":
        n_fw = max(2, min(8, int((budget_cap * 0.90) // float(costs.fixed_wing))))
        groups = [
            {
                "name": "strike_highdive",
                "count": n_fw,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.high_dive",
                "start_xy_m": [-1150.0, -140.0],
                "start_alt_m": 960.0,
                "alt_mode": "AGL",
                "speed_mps": 54.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-350.0, -80.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 15.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": primary_name,
                    "cruise_alt_m": 960.0,
                    "dive_range_m": 780.0,
                    "dive_speed_mps": 68.0,
                },
            }
        ]
        tunable_ranges = {
            "cruise_alt_m": [720.0, 1200.0],
            "dive_range_m": [500.0, 1050.0],
            "dive_speed_mps": [60.0, 78.0],
        }
    elif archetype == "decoy_bait_split":
        n_decoy = max(2, min(6, int((budget_cap * 0.15) // float(costs.decoy))))
        rem = budget_cap - n_decoy * float(costs.decoy)
        n_fw = max(2, min(8, int(rem // float(costs.fixed_wing))))
        groups = [
            {
                "name": "decoy_lead",
                "count": n_decoy,
                "platform": "AIR_FIXED_WING",
                "role": "DECOY",
                "policy": "red.bait_and_split",
                "start_xy_m": [-1050.0, 0.0],
                "start_alt_m": 280.0,
                "alt_mode": "AGL",
                "speed_mps": 52.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-300.0, 0.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.45,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": True,
                "policy_params": {"is_bait": True, "target_site": primary_name},
            },
            {
                "name": "strike_split",
                "count": n_fw,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.bait_and_split",
                "start_xy_m": [-1150.0, -160.0],
                "start_alt_m": 340.0,
                "alt_mode": "AGL",
                "speed_mps": 54.0,
                "wave_delay_s": 3.5,
                "waypoints_xy_m": [[-300.0, -100.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 15.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "is_bait": False,
                    "target_site": primary_name,
                    "split_angle_rad": 0.55,
                    "converge_range_m": 950.0,
                    "dive_range_m": 480.0,
                    "dive_speed_mps": 68.0,
                },
            },
        ]
        tunable_ranges = {
            "split_angle_rad": [0.25, 0.85],
            "converge_range_m": [700.0, 1300.0],
            "dive_range_m": [320.0, 720.0],
            "wave_delay_s": [1.5, 6.5],
        }
    elif archetype == "emcon_flank_noe":
        n_fw = max(2, min(6, int((budget_cap * 0.60) // float(costs.fixed_wing))))
        rem = budget_cap - n_fw * float(costs.fixed_wing) - float(costs.quadcopter)
        n_qd = max(2, min(8, int(max(rem, float(costs.quadcopter)) // float(costs.quadcopter))))
        groups = [
            {
                "name": "isr_scout",
                "count": 1,
                "platform": "AIR_QUADCOPTER",
                "role": "ISR",
                "policy": "red.isr_orbit",
                "start_xy_m": [-650.0, 320.0],
                "start_alt_m": 280.0,
                "alt_mode": "AGL",
                "speed_mps": 18.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-150.0, 260.0]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.02,
                "micro_doppler_rcs": 0.008,
                "bounding_radius_m": 0.45,
                "emitting_rf": False,
                "policy_params": {"orbit_radius_m": 250.0},
            },
            {
                "name": "strike_north_noe",
                "count": n_qd,
                "platform": "AIR_QUADCOPTER",
                "role": "STRIKE",
                "policy": "red.noe",
                "start_xy_m": [-620.0, 420.0],
                "start_alt_m": 50.0,
                "alt_mode": "AGL",
                "speed_mps": 25.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-100.0, 320.0], [secondary_xy[0], secondary_xy[1]]],
                "warhead_mass_kg": 4.5,
                "base_rcs_m2": 0.02,
                "micro_doppler_rcs": 0.008,
                "bounding_radius_m": 0.45,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": secondary_name,
                    "noe_agl_m": 45.0,
                    "popup_range_m": 380.0,
                    "popup_agl_m": 100.0,
                    "dive_range_m": 220.0,
                    "dive_speed_mps": 27.0,
                },
            },
            {
                "name": "strike_south_fw",
                "count": n_fw,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.high_dive",
                "start_xy_m": [-1150.0, -420.0],
                "start_alt_m": 940.0,
                "alt_mode": "AGL",
                "speed_mps": 54.0,
                "wave_delay_s": 2.5,
                "waypoints_xy_m": [[-250.0, -320.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 15.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": primary_name,
                    "cruise_alt_m": 940.0,
                    "dive_range_m": 760.0,
                    "dive_speed_mps": 68.0,
                },
            },
        ]
        tunable_ranges = {
            "noe_agl_m": [32.0, 70.0],
            "dive_range_m": [500.0, 950.0],
            "dive_speed_mps": [56.0, 76.0],
        }
    elif archetype == "wide_flank_saturation":
        n_decoy = max(2, min(5, int((budget_cap * 0.12) // float(costs.decoy))))
        rem = budget_cap - n_decoy * float(costs.decoy) - float(costs.quadcopter)
        fw_cost = max(float(costs.fixed_wing), 1.0)
        n_fw_n = max(1, min(6, int((rem * 0.5) // fw_cost)))
        n_fw_s = max(1, min(6, int((rem - n_fw_n * fw_cost) // fw_cost)))
        groups = [
            {
                "name": "isr_scout",
                "count": 1,
                "platform": "AIR_QUADCOPTER",
                "role": "ISR",
                "policy": "red.isr_orbit",
                "start_xy_m": [-600.0, 350.0],
                "start_alt_m": 320.0,
                "alt_mode": "AGL",
                "speed_mps": 20.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-100.0, 260.0]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.02,
                "micro_doppler_rcs": 0.008,
                "bounding_radius_m": 0.45,
                "emitting_rf": False,
                "policy_params": {"orbit_radius_m": 260.0},
            },
            {
                "name": "decoy_center",
                "count": n_decoy,
                "platform": "AIR_FIXED_WING",
                "role": "DECOY",
                "policy": "red.bait_and_split",
                "start_xy_m": [-1050.0, 0.0],
                "start_alt_m": 300.0,
                "alt_mode": "AGL",
                "speed_mps": 54.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-250.0, 0.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.45,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": True,
                "policy_params": {"is_bait": True, "target_site": primary_name},
            },
            {
                "name": "strike_flank_north",
                "count": n_fw_n,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.high_dive",
                "start_xy_m": [-1120.0, 520.0],
                "start_alt_m": 980.0,
                "alt_mode": "AGL",
                "speed_mps": 56.0,
                "wave_delay_s": 3.0,
                "waypoints_xy_m": [[-220.0, 420.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 16.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": primary_name,
                    "cruise_alt_m": 980.0,
                    "dive_range_m": 820.0,
                    "dive_speed_mps": 72.0,
                },
            },
            {
                "name": "strike_flank_south",
                "count": n_fw_s,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.high_dive",
                "start_xy_m": [-1120.0, -520.0],
                "start_alt_m": 980.0,
                "alt_mode": "AGL",
                "speed_mps": 56.0,
                "wave_delay_s": 3.5,
                "waypoints_xy_m": [[-220.0, -420.0], [secondary_xy[0], secondary_xy[1]]],
                "warhead_mass_kg": 16.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": secondary_name,
                    "cruise_alt_m": 980.0,
                    "dive_range_m": 820.0,
                    "dive_speed_mps": 72.0,
                },
            },
        ]
        tunable_ranges = {
            "cruise_alt_m": [800.0, 1250.0],
            "dive_range_m": [550.0, 1050.0],
            "dive_speed_mps": [62.0, 78.0],
        }
    else:
        # Combined decoy + split fixed-wing + quadcopter saturation + ISR refinement
        n_decoy = max(3, min(7, int((budget_cap * 0.14) // float(costs.decoy))))
        rem = budget_cap - n_decoy * float(costs.decoy) - float(costs.quadcopter)
        n_fw = max(2, min(8, int((rem * 0.72) // float(costs.fixed_wing))))
        rem2 = rem - n_fw * float(costs.fixed_wing)
        n_qd = max(2, min(8, int(max(rem2, float(costs.quadcopter)) // float(costs.quadcopter))))
        groups = [
            {
                "name": "isr_scout",
                "count": 1,
                "platform": "AIR_QUADCOPTER",
                "role": "ISR",
                "policy": "red.isr_orbit",
                "start_xy_m": [-600.0, 340.0],
                "start_alt_m": 320.0,
                "alt_mode": "AGL",
                "speed_mps": 20.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-100.0, 260.0]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.02,
                "micro_doppler_rcs": 0.008,
                "bounding_radius_m": 0.45,
                "emitting_rf": False,
                "policy_params": {"orbit_radius_m": 260.0},
            },
            {
                "name": "decoy_vanguard",
                "count": n_decoy,
                "platform": "AIR_FIXED_WING",
                "role": "DECOY",
                "policy": "red.bait_and_split",
                "start_xy_m": [-1050.0, 40.0],
                "start_alt_m": 320.0,
                "alt_mode": "AGL",
                "speed_mps": 54.0,
                "wave_delay_s": 0.0,
                "waypoints_xy_m": [[-250.0, 20.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 0.0,
                "base_rcs_m2": 0.45,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": True,
                "policy_params": {"is_bait": True, "target_site": primary_name},
            },
            {
                "name": "strike_fw_pincer",
                "count": n_fw,
                "platform": "AIR_FIXED_WING",
                "role": "STRIKE",
                "policy": "red.bait_and_split",
                "start_xy_m": [-1150.0, -320.0],
                "start_alt_m": 880.0,
                "alt_mode": "AGL",
                "speed_mps": 56.0,
                "wave_delay_s": 3.5,
                "waypoints_xy_m": [[-250.0, -240.0], [primary_xy[0], primary_xy[1]]],
                "warhead_mass_kg": 16.0,
                "base_rcs_m2": 0.06,
                "micro_doppler_rcs": 0.0,
                "bounding_radius_m": 0.8,
                "emitting_rf": False,
                "policy_params": {
                    "is_bait": False,
                    "target_site": primary_name,
                    "split_angle_rad": 0.60,
                    "converge_range_m": 950.0,
                    "dive_range_m": 760.0,
                    "dive_speed_mps": 72.0,
                },
            },
            {
                "name": "strike_quad_flank",
                "count": n_qd,
                "platform": "AIR_QUADCOPTER",
                "role": "STRIKE",
                "policy": "red.noe",
                "start_xy_m": [-620.0, 420.0],
                "start_alt_m": 55.0,
                "alt_mode": "AGL",
                "speed_mps": 25.0,
                "wave_delay_s": 2.0,
                "waypoints_xy_m": [[-80.0, 320.0], [secondary_xy[0], secondary_xy[1]]],
                "warhead_mass_kg": 4.5,
                "base_rcs_m2": 0.02,
                "micro_doppler_rcs": 0.008,
                "bounding_radius_m": 0.45,
                "emitting_rf": False,
                "policy_params": {
                    "target_site": secondary_name,
                    "noe_agl_m": 48.0,
                    "popup_range_m": 360.0,
                    "popup_agl_m": 110.0,
                    "dive_range_m": 220.0,
                    "dive_speed_mps": 27.0,
                },
            },
        ]
        tunable_ranges = {
            "split_angle_rad": [0.30, 0.85],
            "dive_range_m": [480.0, 950.0],
            "dive_speed_mps": [60.0, 78.0],
            "wave_delay_s": [2.0, 6.5],
        }

    fitted_groups = _fit_groups_to_budget(groups, budget_cap, costs)
    payload = {
        "candidate_id": f"scripted_gen{generation}_{archetype}",
        "generation": int(generation),
        "description": f"Gen {generation} AAR-guided structural mutation ({archetype}).",
        "red": {
            "budget_limit": float(budget_cap),
            "intel_sigma_m": float(base_scenario.red.intel_sigma_m),
            "groups": fitted_groups,
        },
        "tunable_ranges": tunable_ranges,
    }
    return archetype, payload


def run_scripted_redteam(
    *,
    tier: str = "tier3",
    generations: int = 5,
    n_trials: int = 8,
    tune_method: str = "optuna",
    seed: int = 42,
    output_dir: Path | str = Path("runs"),
    leaderboard_path: Path | str = Path("leaderboard.jsonl"),
    seeds_override: tuple[int, ...] | None = None,
) -> list[CandidateRunSummary]:
    """Run autonomous multi-generation AAR-guided structural mutation & CRN tuning."""
    from cuas_sim.red_team.gauntlet import load_gauntlet_suite

    n_gens = max(1, int(generations))
    out_root = Path(output_dir)
    cand_dir = out_root / "scripted_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    lb_path = Path(leaderboard_path)

    dev_suite = load_gauntlet_suite(tier=tier, split="dev")
    base_scenario = dev_suite.base_scenario
    budget_cap = float(dev_suite.budget_cap)

    summaries: list[CandidateRunSummary] = []
    tried_archetypes: set[str] = set()
    champion: CandidateRunSummary | None = None
    best_heldout_score: float | None = None

    for gen in range(1, n_gens + 1):
        if gen == 1 or champion is None:
            cand_dict = _baseline_candidate_dict(base_scenario, budget_cap)
            cid = str(cand_dict["candidate_id"])
        else:
            _, cand_dict = _mutate_candidate_from_aar(
                champion.aar,
                generation=gen,
                base_scenario=base_scenario,
                budget_cap=budget_cap,
                tried_archetypes=tried_archetypes,
            )
            cid = str(cand_dict["candidate_id"])

        cand_path = cand_dir / f"{cid}.yaml"
        cand_path.write_text(yaml.safe_dump(cand_dict, sort_keys=False), encoding="utf-8")

        summary = evaluate_and_promote_candidate(
            cand_path,
            tier=tier,
            generation=gen,
            agent="scripted",
            candidate_id=cid,
            n_trials=int(n_trials),
            tune_method=tune_method,
            seed=int(seed) + gen,
            output_dir=out_root,
            leaderboard_path=lb_path,
            seeds_override=seeds_override,
            prior_best_score=best_heldout_score,
            use_leaderboard_prior=False,
        )
        summaries.append(summary)
        if best_heldout_score is None or summary.heldout_score > best_heldout_score:
            best_heldout_score = summary.heldout_score
            champion = summary

    return summaries


def format_redteam_summary(summaries: list[CandidateRunSummary]) -> str:
    """Format compact console summary for one or more red-teaming generations."""
    lines: list[str] = []
    for s in summaries:
        loss_counts = s.aar.get("loss_breakdown", {}).get("counts", {})
        lines.append(
            f"[Gen {s.generation} | {s.agent} | {s.tier}] {s.candidate_id}: "
            f"gate={s.gate.elapsed_s:.3f}s, dev={s.dev_score:.4f}, "
            f"heldout={s.heldout_score:.4f} (dV_DAL={s.heldout_dal_mean:.3f} "
            f"CI95=[{s.heldout_dal_ci95[0]:.3f},{s.heldout_dal_ci95[1]:.3f}], "
            f"P_pen={s.heldout_p_pen_mean:.3f}, CER={s.heldout_cer_mean:.3f}, "
            f"worst_blue={s.worst_case_blue_score:.4f}) "
            f"| promoted={s.promoted} | losses={loss_counts} | aar={s.aar_path}"
        )
    return "\n".join(lines)


__all__ = [
    "CandidateRunSummary",
    "ContractGateError",
    "ContractGateResult",
    "evaluate_and_promote_candidate",
    "format_redteam_summary",
    "run_pre_contract_gate",
    "run_scripted_redteam",
    "SCIENTIFIC_FRAMING",
    "MODEL_VALIDITY_ENVELOPE",
]
