"""Adaptive Blue commander search over BlueDefenseOrder and delayed CommandByNegation.

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
``BlueNegationAdvisor`` inspects strictly the double-buffered ``TacticalPicture``
(never ground-truth Red positions or identities). ``optimize_blue_defense_order``
uses only episode MOEs under Common Random Numbers (CRN).
"""

from __future__ import annotations

import math
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from cuas_sim.command.blue_fire_control import BlueCommandState
from cuas_sim.command.picture import TacticalPicture
from cuas_sim.command.schemas import (
    MODEL_VALIDITY_ENVELOPE,
    BlueDefenseOrder,
    NegationOrder,
    NegationOrderType,
    Scenario,
    SiteConfig,
    WcsMode,
)
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import Engine
from cuas_sim.doe.sampler import ScenarioCompileCache, compile_with_reuse
from cuas_sim.io.metrics import SCIENTIFIC_FRAMING, compute_episode_metrics


def compute_blue_loss_score(
    dal_value_destroyed: float,
    cer: float,
    p_penetrate: float = 0.0,
    *,
    dal_weight_coeff: float = 10.0,
    cer_coeff: float = 1.0,
    p_pen_coeff: float = 1.0,
) -> float:
    """Compute composite Blue defense loss objective (lower is better for Blue)."""
    return (
        float(dal_weight_coeff) * float(dal_value_destroyed)
        + float(cer_coeff) * float(cer)
        + float(p_pen_coeff) * float(p_penetrate)
    )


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


@dataclass
class BlueNegationAdvisor:
    """Delayed tactical-picture observer issuing rare CommandByNegation posture shifts.

    Inspects strictly ``TacticalPicture`` (EKF tracks + passive ESM bearings) and
    Blue static ``BlueDefenseOrder`` metadata, emitting ``NegationOrder``s subject to
    human cognitive delay ``[5.0, 15.0] s`` and Blue C2 comms availability.
    """

    cognitive_delay_s: float = 8.0
    saturation_track_threshold: int = 4
    decoy_track_threshold: int = 2
    esm_bearing_threshold: int = 2
    min_ew_shift_rad: float = 0.25
    emcon_threat_range_m: float = 900.0
    emcon_duration_s: float = 10.0
    reserve_track_threshold: int = 5
    cooldown_per_order_type_s: float = 10.0
    enable_emcon_protection: bool = True
    enable_ew_cueing: bool = True
    enable_wcs_adaptation: bool = True
    enable_reserve_release: bool = True
    shift_ew_on_tracks_fallback: bool = True

    _last_issued_t: dict[NegationOrderType, float] = field(default_factory=dict, init=False)
    _jammer_az_est: dict[str, float] = field(default_factory=dict, init=False)
    _emcon_active: bool = field(default=False, init=False)
    _emcon_entered_t: float = field(default=-1.0, init=False)

    def __post_init__(self) -> None:
        delay = float(self.cognitive_delay_s)
        if delay < 5.0 or delay > 15.0:
            raise ValueError(
                f"cognitive_delay_s must lie in [5.0, 15.0] s per SPEC §6.1, got {delay}"
            )

    def reset(self, defense_order: BlueDefenseOrder | None = None) -> None:
        """Reset advisor hysteresis, cooldowns, and initial jammer azimuth estimates."""
        self._last_issued_t.clear()
        self._jammer_az_est.clear()
        self._emcon_active = False
        self._emcon_entered_t = -1.0
        if defense_order is not None:
            for site in defense_order.sites:
                if site.jammer is not None and site.jammer.enabled:
                    self._jammer_az_est[site.name] = float(site.jammer.azimuth_rad)

    def _cooldown_ready(self, otype: NegationOrderType, t: float) -> bool:
        prev = self._last_issued_t.get(otype)
        if prev is None:
            return True
        return (float(t) - prev) >= float(self.cooldown_per_order_type_s)

    def _record_issued(self, order: NegationOrder) -> None:
        self._last_issued_t[order.order_type] = float(order.issue_t)

    def step(
        self,
        picture: TacticalPicture,
        defense_order: BlueDefenseOrder,
        command_state: BlueCommandState | None,
        t: float,
    ) -> list[NegationOrder]:
        """Evaluate delayed ``picture`` at time ``t`` and return any new ``NegationOrder``s."""
        if command_state is not None and command_state.abort_mission:
            return []

        if not self._jammer_az_est:
            for site in defense_order.sites:
                if site.jammer is not None and site.jammer.enabled:
                    self._jammer_az_est[site.name] = float(site.jammer.azimuth_rad)

        orders: list[NegationOrder] = []
        t_now = float(t)
        delay = float(self.cognitive_delay_s)

        n_tracks = int(picture.track_id.shape[0])
        confirmed_mask = picture.confirmed if n_tracks > 0 else np.zeros(0, dtype=bool)
        confirmed_idx = np.flatnonzero(confirmed_mask)

        thresh_rcs = (
            command_state.decoy_rcs_threshold_override
            if command_state is not None
            and command_state.decoy_rcs_threshold_override is not None
            else float(defense_order.decoy_rcs_threshold_m2)
        )

        decoy_idx: list[int] = []
        non_decoy_idx: list[int] = []
        for idx in confirmed_idx:
            is_decoy_flag = bool(picture.is_decoy[idx]) if picture.is_decoy is not None else False
            est_rcs = float(picture.est_rcs_m2[idx]) if picture.est_rcs_m2 is not None else 0.0
            if is_decoy_flag or (thresh_rcs > 0.0 and est_rcs > thresh_rcs):
                decoy_idx.append(int(idx))
            else:
                non_decoy_idx.append(int(idx))

        # 1. Passive ESM bearing or confirmed-track centroid -> SHIFT_EW_SECTOR
        if self.enable_ew_cueing and self._cooldown_ready(
            NegationOrderType.SHIFT_EW_SECTOR, t_now
        ):
            jammer_sites = [
                s for s in defense_order.sites if s.jammer is not None and s.jammer.enabled
            ]
            if jammer_sites:
                target_az: float | None = None
                if len(picture.esm_bearings) >= int(self.esm_bearing_threshold):
                    sx = sum(
                        max(1e-6, float(b.signal_strength)) * math.cos(float(b.bearing_rad))
                        for b in picture.esm_bearings
                    )
                    sy = sum(
                        max(1e-6, float(b.signal_strength)) * math.sin(float(b.bearing_rad))
                        for b in picture.esm_bearings
                    )
                    if math.hypot(sx, sy) > 1e-9:
                        target_az = math.atan2(sy, sx)
                elif self.shift_ew_on_tracks_fallback and non_decoy_idx:
                    pos_ext, _ = picture.extrapolate(t_now)
                    centroid = np.mean(pos_ext[non_decoy_idx, :2], axis=0)
                    jsite = jammer_sites[0]
                    dx = float(centroid[0]) - float(jsite.pos_xy_m[0])
                    dy = float(centroid[1]) - float(jsite.pos_xy_m[1])
                    if math.hypot(dx, dy) > 10.0:
                        target_az = math.atan2(dy, dx)

                if target_az is not None:
                    jsite = jammer_sites[0]
                    cur_az = self._jammer_az_est.get(jsite.name, float(jsite.jammer.azimuth_rad))  # type: ignore[union-attr]
                    delta = abs(float(wrap_pi(target_az - cur_az)))
                    if delta >= float(self.min_ew_shift_rad):
                        order = NegationOrder(
                            issue_t=t_now,
                            cognitive_delay_s=delay,
                            order_type=NegationOrderType.SHIFT_EW_SECTOR,
                            target_site=jsite.name,
                            params={"azimuth_rad": float(wrap_pi(target_az))},
                        )
                        orders.append(order)
                        self._record_issued(order)
                        self._jammer_az_est[jsite.name] = float(wrap_pi(target_az))

        # 2. Track count / decoy discrimination -> SET_WCS
        if self.enable_wcs_adaptation and self._cooldown_ready(NegationOrderType.SET_WCS, t_now):
            eff_wcs_int = (
                command_state.wcs_interceptor_override
                if command_state is not None
                and command_state.wcs_interceptor_override is not None
                else defense_order.wcs_interceptor
            )
            if len(decoy_idx) >= int(self.decoy_track_threshold) and (
                eff_wcs_int == WcsMode.WEAPONS_FREE
            ):
                order = NegationOrder(
                    issue_t=t_now,
                    cognitive_delay_s=delay,
                    order_type=NegationOrderType.SET_WCS,
                    params={
                        "wcs_interceptor": WcsMode.WEAPONS_TIGHT.value,
                        "layer": "interceptor",
                    },
                )
                orders.append(order)
                self._record_issued(order)
            elif len(non_decoy_idx) >= int(self.saturation_track_threshold) and (
                eff_wcs_int == WcsMode.WEAPONS_TIGHT
            ):
                order = NegationOrder(
                    issue_t=t_now,
                    cognitive_delay_s=delay,
                    order_type=NegationOrderType.SET_WCS,
                    params={
                        "wcs_interceptor": WcsMode.WEAPONS_FREE.value,
                        "layer": "interceptor",
                    },
                )
                orders.append(order)
                self._record_issued(order)

        # 3. Close threat to radar site -> TOGGLE_RADAR_EMCON
        if self.enable_emcon_protection and self._cooldown_ready(
            NegationOrderType.TOGGLE_RADAR_EMCON, t_now
        ):
            radar_sites = [
                s for s in defense_order.sites if s.radar is not None and s.radar.enabled
            ]
            if radar_sites:
                rsite = radar_sites[0]
                if not self._emcon_active and non_decoy_idx:
                    pos_ext, _ = picture.extrapolate(t_now)
                    rxy = np.array(rsite.pos_xy_m, dtype=np.float64)
                    dists = np.linalg.norm(pos_ext[non_decoy_idx, :2] - rxy[None, :], axis=1)
                    if float(np.min(dists)) <= float(self.emcon_threat_range_m):
                        order = NegationOrder(
                            issue_t=t_now,
                            cognitive_delay_s=delay,
                            order_type=NegationOrderType.TOGGLE_RADAR_EMCON,
                            target_site=rsite.name,
                            params={"emcon": True},
                        )
                        orders.append(order)
                        self._record_issued(order)
                        self._emcon_active = True
                        self._emcon_entered_t = t_now
                elif self._emcon_active and (t_now - self._emcon_entered_t) >= float(
                    self.emcon_duration_s
                ):
                    order = NegationOrder(
                        issue_t=t_now,
                        cognitive_delay_s=delay,
                        order_type=NegationOrderType.TOGGLE_RADAR_EMCON,
                        target_site=rsite.name,
                        params={"emcon": False},
                    )
                    orders.append(order)
                    self._record_issued(order)
                    self._emcon_active = False

        # 4. High track count -> RELEASE_RESERVE_WAVE
        if (
            self.enable_reserve_release
            and (command_state is None or not command_state.reserve_wave_released)
            and len(non_decoy_idx) >= int(self.reserve_track_threshold)
            and self._cooldown_ready(NegationOrderType.RELEASE_RESERVE_WAVE, t_now)
        ):
            order = NegationOrder(
                issue_t=t_now,
                cognitive_delay_s=delay,
                order_type=NegationOrderType.RELEASE_RESERVE_WAVE,
                params={"salvo_cap": 2},
            )
            orders.append(order)
            self._record_issued(order)

        return orders


@dataclass(frozen=True)
class AdaptiveBlueResult:
    """Result returned by ``optimize_blue_defense_order(...)``."""

    best_blue_order: BlueDefenseOrder
    baseline_blue_order: BlueDefenseOrder
    baseline_score: float
    best_score: float
    score_improvement: float
    baseline_dal_mean: float
    best_dal_mean: float
    baseline_cer_mean: float
    best_cer_mean: float
    baseline_p_pen_mean: float
    best_p_pen_mean: float
    n_trials: int
    seed: int
    eval_seeds: tuple[int, ...]
    best_params: dict[str, Any]
    history: list[dict[str, Any]]
    provenance: dict[str, Any]
    scientific_framing: str = SCIENTIFIC_FRAMING
    model_validity_envelope: tuple[str, ...] = MODEL_VALIDITY_ENVELOPE


def _apply_blue_params(
    base_blue: BlueDefenseOrder,
    params: dict[str, Any],
    bounds_xy_m: tuple[float, float, float, float],
) -> BlueDefenseOrder:
    """Build a candidate ``BlueDefenseOrder`` from search parameters (DAL weights preserved)."""
    xmin, xmax, ymin, ymax = (float(v) for v in bounds_xy_m)
    pad = min(150.0, 0.1 * min(xmax - xmin, ymax - ymin))
    x_lo, x_hi = xmin + pad, xmax - pad
    y_lo, y_hi = ymin + pad, ymax - pad

    # Identify highest-DAL sensor and C2 bunker for DAL protection priority siting bias
    sensor_sites = [s for s in base_blue.sites if s.role in ("RADAR_SITE", "ESM_SITE", "EOIR_SITE")]
    bunker_sites = [s for s in base_blue.sites if s.role == "COMMAND_BUNKER"]
    top_sensor = max(sensor_sites, key=lambda s: float(s.dal_weight)) if sensor_sites else None
    top_bunker = max(bunker_sites, key=lambda s: float(s.dal_weight)) if bunker_sites else None
    dal_priority = str(params.get("dal_protection_priority", "balanced"))

    radar_dx = float(params.get("radar_shift_x_m", 0.0))
    def_dx = float(params.get("defense_shift_x_m", 0.0))
    shorad_dy = float(params.get("shorad_shift_y_m", 0.0))
    launcher_dy = float(params.get("launcher_shift_y_m", 0.0))
    jammer_daz = float(params.get("jammer_azimuth_delta_rad", 0.0))

    new_sites: list[SiteConfig] = []
    for site in base_blue.sites:
        sx, sy = float(site.pos_xy_m[0]), float(site.pos_xy_m[1])
        updates: dict[str, Any] = {}

        if site.role == "RADAR_SITE":
            sx += radar_dx
        elif site.role == "SHORAD_SITE":
            sx += def_dx
            sy += shorad_dy
            if dal_priority == "sensors_first" and top_sensor is not None:
                sx += 0.25 * (float(top_sensor.pos_xy_m[0]) - sx)
                sy += 0.25 * (float(top_sensor.pos_xy_m[1]) - sy)
            elif dal_priority == "c2_first" and top_bunker is not None:
                sx += 0.25 * (float(top_bunker.pos_xy_m[0]) - sx)
                sy += 0.25 * (float(top_bunker.pos_xy_m[1]) - sy)
        elif site.role == "LAUNCHER_SITE":
            sx += def_dx
            sy += launcher_dy
        elif site.role in ("JAMMER_SITE", "EOIR_SITE"):
            sx += 0.5 * def_dx

        if site.role != "COMMAND_BUNKER":
            sx = float(np.clip(sx, x_lo, x_hi))
            sy = float(np.clip(sy, y_lo, y_hi))
            updates["pos_xy_m"] = (sx, sy)

        if site.jammer is not None and site.jammer.enabled and abs(jammer_daz) > 0.0:
            updates["jammer"] = site.jammer.model_copy(
                update={"azimuth_rad": float(wrap_pi(float(site.jammer.azimuth_rad) + jammer_daz))}
            )

        new_sites.append(site.model_copy(update=updates) if updates else site.model_copy(deep=True))

    return base_blue.model_copy(
        update={
            "sites": new_sites,
            "wcs_interceptor": WcsMode(str(params["wcs_interceptor"])),
            "wcs_shorad": WcsMode(str(params["wcs_shorad"])),
            "salvo_cap": int(params["salvo_cap"]),
            "shoot_look_shoot": bool(params["shoot_look_shoot"]),
            "decoy_rcs_threshold_m2": float(params["decoy_rcs_threshold_m2"]),
            "ew_priority": str(params["ew_priority"]),
        }
    )


def _eval_blue_order(
    base_scenario: Scenario,
    blue_order: BlueDefenseOrder,
    eval_seeds: tuple[int, ...],
    cache: ScenarioCompileCache,
    *,
    dal_weight_coeff: float,
    cer_coeff: float,
    p_pen_coeff: float,
) -> dict[str, float]:
    sc = base_scenario.model_copy(deep=True)
    sc.blue = blue_order
    grid_res = float(sc.terrain.grid_res_m)
    compiled = compile_with_reuse(
        sc,
        cache=cache,
        viewshed_res_m=grid_res,
        traversability_res_m=grid_res,
    )
    engine = Engine(compiled, record_telemetry=False)

    dals: list[float] = []
    cers: list[float] = []
    ppens: list[float] = []
    scores: list[float] = []
    for s in eval_seeds:
        res = engine.run_episode(master_seed=int(s))
        moes = compute_episode_metrics(sc, res)
        dal = float(moes["dal_value_destroyed"])
        cer = float(moes["cer"])
        ppen = float(moes["p_penetrate"])
        dals.append(dal)
        cers.append(cer)
        ppens.append(ppen)
        scores.append(
            compute_blue_loss_score(
                dal,
                cer,
                ppen,
                dal_weight_coeff=dal_weight_coeff,
                cer_coeff=cer_coeff,
                p_pen_coeff=p_pen_coeff,
            )
        )

    return {
        "score": float(np.mean(scores)),
        "dal_mean": float(np.mean(dals)),
        "cer_mean": float(np.mean(cers)),
        "p_pen_mean": float(np.mean(ppens)),
    }


def optimize_blue_defense_order(
    base_scenario: Scenario,
    red_candidate_yaml: Path | str | None = None,
    n_trials: int = 8,
    seed: int = 42,
    *,
    eval_seeds: Sequence[int] | None = None,
    dal_weight_coeff: float = 10.0,
    cer_coeff: float = 1.0,
    p_pen_coeff: float = 1.0,
) -> AdaptiveBlueResult:
    """Search ``BlueDefenseOrder`` levers via Optuna/CRN to minimize Blue defense losses.

    Optimizes per-layer WCS posture, ``salvo_cap``, ``shoot_look_shoot``,
    ``decoy_rcs_threshold_m2``, ``ew_priority``, jammer sector azimuth, and bounded
    site siting / DAL protection priority while preserving all site ``dal_weight`` values.
    """
    if red_candidate_yaml is not None:
        from cuas_sim.red_team.gauntlet import merge_candidate_plan

        scenario = merge_candidate_plan(base_scenario, red_candidate_yaml)
    else:
        scenario = base_scenario.model_copy(deep=True)

    seeds_tuple = (
        tuple(int(s) for s in eval_seeds)
        if eval_seeds is not None and len(eval_seeds) > 0
        else (int(seed),)
    )
    baseline_blue = scenario.blue.model_copy(deep=True)
    cache = ScenarioCompileCache()

    base_eval = _eval_blue_order(
        scenario,
        baseline_blue,
        seeds_tuple,
        cache,
        dal_weight_coeff=dal_weight_coeff,
        cer_coeff=cer_coeff,
        p_pen_coeff=p_pen_coeff,
    )

    baseline_params: dict[str, Any] = {
        "wcs_interceptor": baseline_blue.wcs_interceptor.value,
        "wcs_shorad": baseline_blue.wcs_shorad.value,
        "salvo_cap": int(baseline_blue.salvo_cap),
        "shoot_look_shoot": bool(baseline_blue.shoot_look_shoot),
        "decoy_rcs_threshold_m2": float(
            np.clip(round(float(baseline_blue.decoy_rcs_threshold_m2), 2), 0.04, 0.35)
        ),
        "ew_priority": str(
            baseline_blue.ew_priority
            if baseline_blue.ew_priority in ("comms_first", "gnss_first", "balanced")
            else "comms_first"
        ),
        "jammer_azimuth_delta_rad": 0.0,
        "radar_shift_x_m": 0.0,
        "defense_shift_x_m": 0.0,
        "shorad_shift_y_m": 0.0,
        "launcher_shift_y_m": 0.0,
        "dal_protection_priority": "balanced",
    }

    history: list[dict[str, Any]] = [
        {
            "trial": 0,
            "label": "baseline",
            "params": dict(baseline_params),
            **base_eval,
        }
    ]

    best_blue = baseline_blue
    best_eval = dict(base_eval)
    best_params = dict(baseline_params)

    has_jammer = any(s.jammer is not None and s.jammer.enabled for s in baseline_blue.sites)
    bounds_xy = scenario.terrain.bounds_xy_m

    if int(n_trials) > 0:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(
            seed=int(seed),
            n_startup_trials=min(3, max(1, int(n_trials) // 2)),
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)

        # Seed Optuna with tightened decoy-discrimination candidate so small trial budgets
        # immediately explore high-leverage C2 adjustments alongside baseline.
        study.enqueue_trial(
            {
                "wcs_interceptor": WcsMode.WEAPONS_TIGHT.value,
                "wcs_shorad": WcsMode.WEAPONS_FREE.value,
                "salvo_cap": 1,
                "shoot_look_shoot": True,
                "decoy_rcs_threshold_m2": 0.10,
                "ew_priority": "comms_first",
                "jammer_azimuth_delta_rad": 0.0,
                "radar_shift_x_m": 0.0,
                "defense_shift_x_m": 0.0,
                "shorad_shift_y_m": 0.0,
                "launcher_shift_y_m": 0.0,
                "dal_protection_priority": "sensors_first",
            }
        )

        def _objective(trial: optuna.Trial) -> float:
            params: dict[str, Any] = {
                "wcs_interceptor": trial.suggest_categorical(
                    "wcs_interceptor",
                    [WcsMode.WEAPONS_FREE.value, WcsMode.WEAPONS_TIGHT.value],
                ),
                "wcs_shorad": trial.suggest_categorical(
                    "wcs_shorad",
                    [WcsMode.WEAPONS_FREE.value, WcsMode.WEAPONS_TIGHT.value],
                ),
                "salvo_cap": trial.suggest_int("salvo_cap", 1, 2),
                "shoot_look_shoot": trial.suggest_categorical("shoot_look_shoot", [True, False]),
                "decoy_rcs_threshold_m2": trial.suggest_float(
                    "decoy_rcs_threshold_m2", 0.04, 0.35, step=0.01
                ),
                "ew_priority": trial.suggest_categorical(
                    "ew_priority", ["comms_first", "gnss_first", "balanced"]
                ),
                "jammer_azimuth_delta_rad": (
                    trial.suggest_float("jammer_azimuth_delta_rad", -0.85, 0.85, step=0.05)
                    if has_jammer
                    else 0.0
                ),
                "radar_shift_x_m": trial.suggest_float("radar_shift_x_m", -120.0, 120.0, step=20.0),
                "defense_shift_x_m": trial.suggest_float(
                    "defense_shift_x_m", -160.0, 160.0, step=20.0
                ),
                "shorad_shift_y_m": trial.suggest_float(
                    "shorad_shift_y_m", -160.0, 160.0, step=20.0
                ),
                "launcher_shift_y_m": trial.suggest_float(
                    "launcher_shift_y_m", -160.0, 160.0, step=20.0
                ),
                "dal_protection_priority": trial.suggest_categorical(
                    "dal_protection_priority", ["balanced", "sensors_first", "c2_first"]
                ),
            }
            cand_blue = _apply_blue_params(baseline_blue, params, bounds_xy)
            ev = _eval_blue_order(
                scenario,
                cand_blue,
                seeds_tuple,
                cache,
                dal_weight_coeff=dal_weight_coeff,
                cer_coeff=cer_coeff,
                p_pen_coeff=p_pen_coeff,
            )
            history.append(
                {
                    "trial": int(trial.number + 1),
                    "label": f"trial_{trial.number + 1}",
                    "params": dict(params),
                    **ev,
                }
            )
            return float(ev["score"])

        study.optimize(_objective, n_trials=int(n_trials), n_jobs=1)

        best_trial = study.best_trial
        if float(best_trial.value) < float(best_eval["score"]):
            best_params = dict(best_trial.params)
            if not has_jammer:
                best_params["jammer_azimuth_delta_rad"] = 0.0
            best_blue = _apply_blue_params(baseline_blue, best_params, bounds_xy)
            # Retrieve matching evaluation record
            for row in history[1:]:
                if int(row["trial"]) == int(best_trial.number + 1):
                    best_eval = {
                        "score": float(row["score"]),
                        "dal_mean": float(row["dal_mean"]),
                        "cer_mean": float(row["cer_mean"]),
                        "p_pen_mean": float(row["p_pen_mean"]),
                    }
                    break

    repo_dir = Path(__file__).resolve().parents[3]
    provenance: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "git_sha": _git_sha(repo_dir),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "optuna_version": optuna.__version__,
        "base_scenario_name": scenario.name,
        "base_scenario_sha256": scenario.sha256(),
        "red_candidate_yaml": str(red_candidate_yaml) if red_candidate_yaml is not None else None,
        "eval_seeds": list(seeds_tuple),
        "n_trials": int(n_trials),
        "seed": int(seed),
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }

    return AdaptiveBlueResult(
        best_blue_order=best_blue,
        baseline_blue_order=baseline_blue,
        baseline_score=float(base_eval["score"]),
        best_score=float(best_eval["score"]),
        score_improvement=float(base_eval["score"] - best_eval["score"]),
        baseline_dal_mean=float(base_eval["dal_mean"]),
        best_dal_mean=float(best_eval["dal_mean"]),
        baseline_cer_mean=float(base_eval["cer_mean"]),
        best_cer_mean=float(best_eval["cer_mean"]),
        baseline_p_pen_mean=float(base_eval["p_pen_mean"]),
        best_p_pen_mean=float(best_eval["p_pen_mean"]),
        n_trials=int(n_trials),
        seed=int(seed),
        eval_seeds=seeds_tuple,
        best_params=best_params,
        history=history,
        provenance=provenance,
    )


__all__ = [
    "AdaptiveBlueResult",
    "BlueNegationAdvisor",
    "compute_blue_loss_score",
    "optimize_blue_defense_order",
]
