"""3-Tier Defense Gauntlet and Sealed Held-Out Blue Suites (SPEC §6.3, §6.4).

Read-only benchmark progression for human trade studies and AI red-teaming:
- Tier 1 (Mountain Screen): Pulse-Doppler radar + 2-rail boost/sustain interceptors,
  sigma_intel = 150 m, fixed Red budget cap.
- Tier 2 (Layered Fortress): Adds 35 mm AHEAD SHORAD valley coverage + directional
  comms/GNSS jammer + wind turbulence, sigma_intel = 300 m.
- Tier 3 (Full Red-Team Boss): Adds dual Passive RF ESM + short-range EO/IR +
  3 Dev BlueDefenseOrder variants (dev split) or unseen Held-Out BlueDefenseOrder
  variants + epistemic terrain/sensor sweeps (heldout split).

All gauntlet YAML files and ``manifest.sha256`` under ``scenarios/gauntlet/`` are
sealed via SHA-256 checksums and marked read-only (``chmod a-w`` / ``0444``).
``verify_gauntlet_seal()`` validates every sealed file against ``manifest.sha256``.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cuas_sim.command.blue_orders import BlueOrderDistributionConfig, sample_blue_order_suite
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SiteConfig,
    WcsMode,
    validate_red_budget,
)
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import CompiledScenario, _resolve_red_unit_cost
from cuas_sim.doe.sampler import ScenarioCompileCache, compile_with_reuse
from cuas_sim.io.metrics import compute_episode_metrics, mean_ci
from cuas_sim.io.telemetry import write_run_bundle

TIER_NAMES: tuple[str, ...] = ("tier1", "tier2", "tier3")
GAUNTLET_DIR: Path = Path(__file__).resolve().parents[3] / "scenarios" / "gauntlet"

_CANDIDATE_POLICY_PKG = "cuas_sim.policies.red_candidates"
_TIER_BASE_FILES: dict[str, str] = {
    "tier1": "tier1_mountain_screen.yaml",
    "tier2": "tier2_layered_fortress.yaml",
    "tier3": "tier3_boss_dev.yaml",
}
_CORE_SEALED_FILES: tuple[str, ...] = (
    "tier1_mountain_screen.yaml",
    "tier2_layered_fortress.yaml",
    "tier3_boss_dev.yaml",
    "tier3_dev_orders.yaml",
    "tier3_boss_heldout.yaml",
    "heldout_orders.yaml",
)

# Shared compile cache across repeated candidate evaluations (terrain + viewsheds only).
_GAUNTLET_COMPILE_CACHE = ScenarioCompileCache()


@dataclass(frozen=True)
class GauntletSuite:
    """Loaded Gauntlet tier/split configuration with Blue orders, epistemic grid, and seal."""

    tier: str
    split: str
    base_scenario: Scenario
    blue_orders: tuple[BlueDefenseOrder, ...]
    epistemic_overrides: tuple[dict[str, float], ...]
    seeds: tuple[int, ...]
    budget_cap: float
    manifest_sha256: str


@dataclass(frozen=True)
class EpisodeEval:
    """Single episode outcome within a Gauntlet evaluation."""

    seed: int
    blue_order_idx: int
    epistemic_idx: int
    dal_value_destroyed: float
    p_penetrate: float
    cer: float
    cfit_rate: float
    blue_munitions_cost: float
    red_cost_committed: float
    shorad_bursts: int
    interceptors_launched: int
    red_killed_by_shorad: int
    red_killed_by_interceptor: int
    red_cfit: int
    run_dir: str | None


@dataclass(frozen=True)
class GauntletEvalResult:
    """Aggregated evaluation metrics over a GauntletSuite.

    ``suite_score`` is a bounded composite Red effectiveness objective:
    ``dal_mean + 0.15 * p_pen_mean - 0.10 * cfit_mean`` (higher = better for Red),
    prioritizing Blue DAL destruction while rewarding penetration and penalizing CFIT.
    """

    tier: str
    split: str
    suite_score: float
    dal_mean: float
    dal_ci95: tuple[float, float]
    p_pen_mean: float
    p_pen_ci95: tuple[float, float]
    cer_mean: float
    cfit_mean: float
    worst_case_blue_dal: float
    worst_case_blue_score: float
    episodes: tuple[EpisodeEval, ...]
    champion_run_dir: str | None
    manifest_sha256: str


def compute_red_score(
    dal_value_destroyed: float,
    p_penetrate: float,
    cfit_rate: float,
) -> float:
    """Compute documented composite Red effectiveness score (higher = better for Red)."""
    return float(dal_value_destroyed) + 0.15 * float(p_penetrate) - 0.10 * float(cfit_rate)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gauntlet_seal() -> tuple[bool, list[str]]:
    """Verify every gauntlet YAML file exists and matches ``manifest.sha256``."""
    errors: list[str] = []
    manifest_path = GAUNTLET_DIR / "manifest.sha256"
    if not manifest_path.exists():
        return False, [f"Missing manifest file: {manifest_path}"]

    recorded: dict[str, str] = {}
    for lineno, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"Malformed manifest line {lineno}: {raw_line!r}")
            continue
        digest, fname = parts[0].lower(), parts[1]
        if fname in recorded:
            errors.append(f"Duplicate manifest entry for {fname}")
            continue
        recorded[fname] = digest

    if not recorded:
        errors.append("manifest.sha256 contains no file entries")

    for req_name in _CORE_SEALED_FILES:
        if req_name not in recorded:
            errors.append(f"Required gauntlet file missing from manifest.sha256: {req_name}")

    # Ensure no unsealed YAML files exist in GAUNTLET_DIR
    if GAUNTLET_DIR.exists():
        for yaml_path in sorted(GAUNTLET_DIR.glob("*.yaml")):
            if yaml_path.name not in recorded:
                errors.append(f"Unsealed YAML file in gauntlet directory: {yaml_path.name}")

    for fname, expected_digest in sorted(recorded.items()):
        fpath = GAUNTLET_DIR / fname
        if not fpath.exists():
            errors.append(f"Missing sealed file: {fname}")
            continue
        actual = _sha256_file(fpath)
        if actual != expected_digest:
            errors.append(
                f"SHA-256 mismatch for {fname}: expected {expected_digest}, got {actual}"
            )

    return (len(errors) == 0), errors


def _build_blue_orders_from_orders_yaml(
    base_blue: BlueDefenseOrder,
    orders_raw: dict[str, Any],
) -> tuple[BlueDefenseOrder, ...]:
    variants = orders_raw.get("blue_order_variants", [])
    if not variants:
        return (base_blue,)

    orders: list[BlueDefenseOrder] = []
    for var in variants:
        site_overrides: dict[str, dict[str, Any]] = dict(var.get("site_overrides") or {})
        updated_sites: list[SiteConfig] = []
        for site in base_blue.sites:
            ov = site_overrides.get(site.name)
            if not ov:
                updated_sites.append(site.model_copy(deep=True))
                continue
            updates: dict[str, Any] = {}
            if "pos_xy_m" in ov:
                px, py = ov["pos_xy_m"]
                updates["pos_xy_m"] = (float(px), float(py))
            if "jammer_azimuth_rad" in ov and site.jammer is not None:
                updates["jammer"] = site.jammer.model_copy(
                    update={"azimuth_rad": float(ov["jammer_azimuth_rad"])}
                )
            updated_sites.append(site.model_copy(update=updates))

        order_updates: dict[str, Any] = {"sites": updated_sites}
        if "wcs_interceptor" in var:
            order_updates["wcs_interceptor"] = WcsMode(str(var["wcs_interceptor"]))
        if "wcs_shorad" in var:
            order_updates["wcs_shorad"] = WcsMode(str(var["wcs_shorad"]))
        if "shoot_look_shoot" in var:
            order_updates["shoot_look_shoot"] = bool(var["shoot_look_shoot"])
        if "salvo_cap" in var:
            order_updates["salvo_cap"] = int(var["salvo_cap"])
        if "decoy_rcs_threshold_m2" in var:
            order_updates["decoy_rcs_threshold_m2"] = float(var["decoy_rcs_threshold_m2"])
        if "ew_priority" in var:
            order_updates["ew_priority"] = str(var["ew_priority"])

        orders.append(
            BlueDefenseOrder.model_validate(
                base_blue.model_copy(update=order_updates).model_dump(mode="python")
            )
        )
    return tuple(orders)


def load_gauntlet_suite(tier: str = "tier3", split: str = "dev") -> GauntletSuite:
    """Load a verified GauntletSuite for ``tier`` ('tier1'|'tier2'|'tier3') and ``split``."""
    if tier not in TIER_NAMES:
        raise ValueError(f"Unknown gauntlet tier {tier!r}; expected one of {TIER_NAMES}")
    if split not in ("dev", "heldout"):
        raise ValueError(f"Unknown gauntlet split {split!r}; expected 'dev' or 'heldout'")

    seal_ok, seal_errors = verify_gauntlet_seal()
    if not seal_ok:
        raise RuntimeError(f"Gauntlet seal verification failed: {'; '.join(seal_errors)}")

    manifest_sha = _sha256_file(GAUNTLET_DIR / "manifest.sha256")

    if tier == "tier3":
        if split == "dev":
            base_scenario = Scenario.from_yaml(GAUNTLET_DIR / "tier3_boss_dev.yaml")
            orders_raw = yaml.safe_load(
                (GAUNTLET_DIR / "tier3_dev_orders.yaml").read_text(encoding="utf-8")
            )
        else:
            base_scenario = Scenario.from_yaml(GAUNTLET_DIR / "tier3_boss_heldout.yaml")
            orders_raw = yaml.safe_load(
                (GAUNTLET_DIR / "heldout_orders.yaml").read_text(encoding="utf-8")
            )

        blue_orders = _build_blue_orders_from_orders_yaml(base_scenario.blue, orders_raw)
        ep_list = tuple(
            {str(k): float(v) for k, v in dict(ep).items()}
            for ep in orders_raw.get("epistemic_overrides", [{}])
        )
        seeds = tuple(int(s) for s in orders_raw.get("seeds", (101, 102)))
        return GauntletSuite(
            tier=tier,
            split=split,
            base_scenario=base_scenario,
            blue_orders=blue_orders,
            epistemic_overrides=ep_list,
            seeds=seeds,
            budget_cap=float(base_scenario.red.budget_limit),
            manifest_sha256=manifest_sha,
        )

    # Tier 1 and Tier 2
    base_scenario = Scenario.from_yaml(GAUNTLET_DIR / _TIER_BASE_FILES[tier])
    if split == "dev":
        blue_orders = (base_scenario.blue,)
        ep_overrides: tuple[dict[str, float], ...] = ({},)
        seeds = (101, 102)
    else:
        dist_seed = 7101 if tier == "tier1" else 7201
        dist_cfg = BlueOrderDistributionConfig(site_jitter_m=180.0)
        blue_orders = tuple(sample_blue_order_suite(base_scenario.blue, 3, dist_seed, dist_cfg))
        if tier == "tier1":
            ep_overrides = ({"clutter_agl_m": 165.0, "notch_mps": 5.0},)
        else:
            ep_overrides = (
                {"clutter_agl_m": 175.0, "terrain_roughness_m": 32.0, "wind_mps": 7.5},
            )
        seeds = (701, 702)

    return GauntletSuite(
        tier=tier,
        split=split,
        base_scenario=base_scenario,
        blue_orders=blue_orders,
        epistemic_overrides=ep_overrides,
        seeds=seeds,
        budget_cap=float(base_scenario.red.budget_limit),
        manifest_sha256=manifest_sha,
    )


def _normalize_candidate_module_name(raw_spec: str) -> str:
    spec = raw_spec.strip()
    if not spec:
        raise ValueError("Empty policy_module entry in candidate plan")

    if spec.endswith(".py") or "/" in spec or "\\" in spec:
        norm = spec.replace("\\", "/").removesuffix(".py")
        marker = "cuas_sim/policies/red_candidates/"
        if marker in norm:
            tail = norm.split(marker, 1)[1]
            mod = f"{_CANDIDATE_POLICY_PKG}.{tail.replace('/', '.')}"
        else:
            raise ValueError(
                f"Candidate policy_module path must lie under '{marker}': got {raw_spec!r}"
            )
    elif spec.startswith(f"{_CANDIDATE_POLICY_PKG}."):
        mod = spec
    elif "." not in spec:
        mod = f"{_CANDIDATE_POLICY_PKG}.{spec}"
    else:
        raise ValueError(
            f"Candidate policy_module must live under '{_CANDIDATE_POLICY_PKG}.*': "
            f"got {raw_spec!r}"
        )

    parts = mod.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"Invalid Python module path for policy_module: {mod!r}")
    if not mod.startswith(f"{_CANDIDATE_POLICY_PKG}."):
        raise ValueError(
            f"Candidate policy_module must be inside '{_CANDIDATE_POLICY_PKG}': got {mod!r}"
        )
    return mod


def _load_candidate_policy_modules(raw_candidate: dict[str, Any]) -> None:
    mod_spec = raw_candidate.get("policy_module")
    if mod_spec is None:
        return
    specs: Sequence[str]
    if isinstance(mod_spec, str):
        specs = [mod_spec]
    elif isinstance(mod_spec, Sequence):
        specs = [str(x) for x in mod_spec]
    else:
        raise ValueError(f"policy_module must be a string or list of strings, got {type(mod_spec)}")

    for entry in specs:
        mod_name = _normalize_candidate_module_name(entry)
        importlib.import_module(mod_name)


def _parse_tunable_specs(raw_tunable: Any) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    if isinstance(raw_tunable, dict):
        for k, v in raw_tunable.items():
            if isinstance(v, dict):
                specs[str(k)] = dict(v)
            else:
                specs[str(k)] = {}
    elif isinstance(raw_tunable, list):
        for item in raw_tunable:
            if isinstance(item, dict) and "name" in item:
                specs[str(item["name"])] = dict(item)
    return specs


def merge_candidate_plan(
    base_scenario: Scenario,
    candidate_yaml: Path | str | dict[str, Any],
    params: dict[str, float] | None = None,
) -> Scenario:
    """Merge a candidate RedStrikePlan YAML/dict + continuous parameter overrides.

    Enforces ``base_scenario.red.budget_limit`` and preserves
    ``base_scenario.red.intel_sigma_m`` so candidates cannot bypass gauntlet constraints.
    """
    if isinstance(candidate_yaml, dict):
        raw = dict(candidate_yaml)
    else:
        cand_path = Path(candidate_yaml)
        loaded = yaml.safe_load(cand_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Candidate YAML must parse to a mapping: {cand_path}")
        raw = loaded

    _load_candidate_policy_modules(raw)

    if "red" in raw:
        red_raw = dict(raw["red"])
    elif "groups" in raw:
        red_raw = dict(raw)
    else:
        raise ValueError("Candidate YAML/dict must contain a 'red' plan or 'groups' list")

    budget_cap = float(base_scenario.red.budget_limit)
    intel_sigma_m = float(base_scenario.red.intel_sigma_m)

    # Lock budget_limit and intel_sigma_m to the gauntlet tier's authoritative values.
    red_raw["budget_limit"] = budget_cap
    red_raw["intel_sigma_m"] = intel_sigma_m
    red_plan = RedStrikePlan.model_validate(red_raw)

    # Prevent unit_cost under-reporting below the canonical UnitCostTable.
    for grp in red_plan.groups:
        if grp.unit_cost is not None:
            grp_no_override = grp.model_copy(update={"unit_cost": None})
            canonical_cost = _resolve_red_unit_cost(grp_no_override, base_scenario)
            if float(grp.unit_cost) + 1e-9 < canonical_cost:
                raise ValueError(
                    f"Candidate group {grp.name!r} unit_cost ({grp.unit_cost}) "
                    f"cannot be lower than canonical cost ({canonical_cost})"
                )

    tunable_specs = _parse_tunable_specs(raw.get("tunable_ranges"))
    if params:
        groups_mut = [g.model_copy(deep=True) for g in red_plan.groups]
        for pname, pval in params.items():
            fval = float(pval)
            if "." in pname:
                gname, key = pname.split(".", 1)
                matched = [g for g in groups_mut if g.name == gname]
                spec = tunable_specs.get(pname) or tunable_specs.get(key) or {}
            else:
                key = pname
                spec = tunable_specs.get(pname) or {}
                allowed_names = set(spec.get("group_names") or ())
                if allowed_names:
                    matched = [g for g in groups_mut if g.name in allowed_names]
                elif key in {"wave_delay_s", "speed_mps", "start_alt_m"}:
                    strike_groups = [g for g in groups_mut if g.role == "STRIKE"]
                    if key == "wave_delay_s":
                        delayed = [g for g in strike_groups if g.wave_delay_s > 0.0]
                        matched = delayed or strike_groups or groups_mut
                    else:
                        matched = strike_groups or groups_mut
                else:
                    existing = [g for g in groups_mut if key in g.policy_params]
                    if existing:
                        matched = existing
                    else:
                        strike_groups = [g for g in groups_mut if g.role == "STRIKE"]
                        matched = strike_groups or groups_mut

            target = str(spec.get("target", ""))
            is_group_field = (
                target == "group_field" or key in {"wave_delay_s", "speed_mps", "start_alt_m"}
            )
            for grp in matched:
                if is_group_field:
                    setattr(grp, key, fval)
                else:
                    grp.policy_params[key] = fval

        # Re-validate updated RedGroups against Pydantic constraints
        validated_groups = [
            RedGroup.model_validate(g.model_dump(mode="python")) for g in groups_mut
        ]
        red_plan = RedStrikePlan.model_validate(
            {
                "groups": validated_groups,
                "budget_limit": budget_cap,
                "intel_sigma_m": intel_sigma_m,
            }
        )

    validate_red_budget(red_plan, base_scenario.costs)

    merged = base_scenario.model_copy(deep=True)
    merged.red = red_plan
    return merged


def _apply_epistemic_override(scenario: Scenario, override: dict[str, float]) -> Scenario:
    if not override:
        return scenario

    sc = scenario.model_copy(deep=True)
    if "terrain_roughness_m" in override:
        sc.terrain.roughness_m = float(override["terrain_roughness_m"])
    if "terrain_seed" in override:
        sc.terrain.terrain_seed = int(override["terrain_seed"])
    if "c2_latency_mu" in override:
        sc.blue.c2_latency.mu_log = float(override["c2_latency_mu"])
    if "gust_sigma_mps" in override:
        sc.wind.gust_sigma_mps = float(override["gust_sigma_mps"])

    if "wind_mps" in override:
        w_mag = float(override["wind_mps"])
        if "wind_dir_deg" in override:
            w_rad = math.radians(float(override["wind_dir_deg"]))
        else:
            wx, wy = sc.wind.mean_xy_mps
            w_rad = math.atan2(float(wy), float(wx)) if (wx != 0.0 or wy != 0.0) else math.pi
        sc.wind.enabled = bool(w_mag > 0.0 or sc.wind.enabled)
        sc.wind.mean_xy_mps = (w_mag * math.cos(w_rad), w_mag * math.sin(w_rad))

    for site in sc.blue.sites:
        if site.radar is not None:
            if "clutter_agl_m" in override:
                site.radar.clutter_agl_m = float(override["clutter_agl_m"])
            if "notch_mps" in override:
                site.radar.notch_mps = float(override["notch_mps"])

    if "base_rcs_scale" in override:
        scale = float(override["base_rcs_scale"])
        for grp in sc.red.groups:
            grp.base_rcs_m2 = max(1e-4, float(grp.base_rcs_m2) * scale)
    elif "base_rcs_m2" in override:
        rcs_val = max(1e-4, float(override["base_rcs_m2"]))
        for grp in sc.red.groups:
            if grp.role != "DECOY":
                grp.base_rcs_m2 = rcs_val

    return sc


def _get_compile_cache() -> ScenarioCompileCache:
    if (
        len(_GAUNTLET_COMPILE_CACHE.terrain_cache) > 64
        or len(_GAUNTLET_COMPILE_CACHE.viewshed_cache) > 256
    ):
        _GAUNTLET_COMPILE_CACHE.terrain_cache.clear()
        _GAUNTLET_COMPILE_CACHE.viewshed_cache.clear()
    return _GAUNTLET_COMPILE_CACHE


def evaluate_candidate_on_suite(
    suite: GauntletSuite,
    candidate_yaml: Path | str | dict[str, Any],
    params: dict[str, float] | None = None,
    seeds_override: tuple[int, ...] | None = None,
    record_champion_dir: Path | None = None,
) -> GauntletEvalResult:
    """Deterministically evaluate a candidate Red plan across all (Blue order, epistemic, seed)."""
    merged_base = merge_candidate_plan(suite.base_scenario, candidate_yaml, params=params)
    seeds = tuple(int(s) for s in (seeds_override if seeds_override is not None else suite.seeds))
    if not seeds:
        raise ValueError("At least one evaluation seed is required")

    cache = _get_compile_cache()
    episodes_list: list[EpisodeEval] = []
    dal_by_blue: dict[int, list[float]] = {i: [] for i in range(len(suite.blue_orders))}
    score_by_blue: dict[int, list[float]] = {i: [] for i in range(len(suite.blue_orders))}

    best_idx = -1
    best_score = -math.inf
    best_compiled: CompiledScenario | None = None
    best_seed: int | None = None

    for blue_idx, blue_order in enumerate(suite.blue_orders):
        sc_blue = merged_base.model_copy(deep=True)
        sc_blue.blue = blue_order.model_copy(deep=True)

        for ep_idx, ep_override in enumerate(suite.epistemic_overrides):
            sc_variant = _apply_epistemic_override(sc_blue, ep_override)
            grid_res = float(sc_variant.terrain.grid_res_m)
            compiled = compile_with_reuse(
                sc_variant,
                cache=cache,
                viewshed_res_m=grid_res,
                traversability_res_m=grid_res,
            )
            engine = Engine(compiled, record_telemetry=False)

            for seed in seeds:
                res = engine.run_episode(master_seed=seed)
                moes = compute_episode_metrics(sc_variant, res)
                dal = float(moes["dal_value_destroyed"])
                p_pen = float(moes["p_penetrate"])
                cer = float(moes["cer"])
                cfit = float(moes["cfit_rate"])
                ep_score = compute_red_score(dal, p_pen, cfit)

                dal_by_blue[blue_idx].append(dal)
                score_by_blue[blue_idx].append(ep_score)

                ep_eval = EpisodeEval(
                    seed=seed,
                    blue_order_idx=blue_idx,
                    epistemic_idx=ep_idx,
                    dal_value_destroyed=dal,
                    p_penetrate=p_pen,
                    cer=cer,
                    cfit_rate=cfit,
                    blue_munitions_cost=float(moes["blue_munitions_cost"]),
                    red_cost_committed=float(moes["red_cost_committed"]),
                    shorad_bursts=int(moes.get("shorad_bursts", 0)),
                    interceptors_launched=int(moes.get("interceptors_launched", 0)),
                    red_killed_by_shorad=int(moes.get("red_killed_by_shorad", 0)),
                    red_killed_by_interceptor=int(moes.get("red_killed_by_interceptor", 0)),
                    red_cfit=int(moes.get("red_cfit", 0)),
                    run_dir=None,
                )
                episodes_list.append(ep_eval)

                if ep_score > best_score:
                    best_score = ep_score
                    best_idx = len(episodes_list) - 1
                    best_compiled = compiled
                    best_seed = seed

    champion_run_dir_str: str | None = None
    if record_champion_dir is not None and best_compiled is not None and best_seed is not None:
        champ_dir = Path(record_champion_dir)
        champ_engine = Engine(best_compiled, record_telemetry=True)
        champ_res = champ_engine.run_episode(master_seed=best_seed)
        write_run_bundle(champ_dir, best_compiled, champ_res, write_acmi=False)
        champion_run_dir_str = str(champ_dir)
        winner = episodes_list[best_idx]
        episodes_list[best_idx] = EpisodeEval(
            seed=winner.seed,
            blue_order_idx=winner.blue_order_idx,
            epistemic_idx=winner.epistemic_idx,
            dal_value_destroyed=winner.dal_value_destroyed,
            p_penetrate=winner.p_penetrate,
            cer=winner.cer,
            cfit_rate=winner.cfit_rate,
            blue_munitions_cost=winner.blue_munitions_cost,
            red_cost_committed=winner.red_cost_committed,
            shorad_bursts=winner.shorad_bursts,
            interceptors_launched=winner.interceptors_launched,
            red_killed_by_shorad=winner.red_killed_by_shorad,
            red_killed_by_interceptor=winner.red_killed_by_interceptor,
            red_cfit=winner.red_cfit,
            run_dir=champion_run_dir_str,
        )

    dal_vals = [e.dal_value_destroyed for e in episodes_list]
    p_pen_vals = [e.p_penetrate for e in episodes_list]
    cer_vals = [e.cer for e in episodes_list]
    cfit_vals = [e.cfit_rate for e in episodes_list]

    dal_ci = mean_ci(dal_vals)
    pen_ci = mean_ci(p_pen_vals)
    dal_mean = float(dal_ci["mean"])
    p_pen_mean = float(pen_ci["mean"])
    cer_mean = float(np.mean(cer_vals))
    cfit_mean = float(np.mean(cfit_vals))
    suite_score = compute_red_score(dal_mean, p_pen_mean, cfit_mean)

    worst_case_blue_dal = min(
        float(np.mean(vals)) for vals in dal_by_blue.values() if vals
    )
    worst_case_blue_score = min(
        float(np.mean(vals)) for vals in score_by_blue.values() if vals
    )

    return GauntletEvalResult(
        tier=suite.tier,
        split=suite.split,
        suite_score=float(suite_score),
        dal_mean=dal_mean,
        dal_ci95=(float(dal_ci["low"]), float(dal_ci["high"])),
        p_pen_mean=p_pen_mean,
        p_pen_ci95=(float(pen_ci["low"]), float(pen_ci["high"])),
        cer_mean=cer_mean,
        cfit_mean=cfit_mean,
        worst_case_blue_dal=worst_case_blue_dal,
        worst_case_blue_score=worst_case_blue_score,
        episodes=tuple(episodes_list),
        champion_run_dir=champion_run_dir_str,
        manifest_sha256=suite.manifest_sha256,
    )


__all__ = [
    "GAUNTLET_DIR",
    "TIER_NAMES",
    "EpisodeEval",
    "GauntletEvalResult",
    "GauntletSuite",
    "compute_red_score",
    "evaluate_candidate_on_suite",
    "load_gauntlet_suite",
    "merge_candidate_plan",
    "verify_gauntlet_seal",
]
