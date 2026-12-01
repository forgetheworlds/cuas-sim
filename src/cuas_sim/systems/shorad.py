"""SHORAD turret lead, analytic AHEAD airburst, MC dispersion, and 50 Hz system (SPEC §5.5)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cuas_sim.command.observation import build_effector_view
from cuas_sim.command.picture import EffectorView, LaunchOrder
from cuas_sim.command.schemas import ShoradConfig
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.events import EventType
from cuas_sim.core.state import MAX_SLOTS, Team
from cuas_sim.terrain.viewshed import los_dda

if TYPE_CHECKING:
    from cuas_sim.core.engine import EpisodeContext
    from cuas_sim.core.scenario import CompiledScenario



def ballistic_lead_point(
    target_pos: ArrayLike,
    target_vel: ArrayLike,
    gun_pos: ArrayLike,
    shell_speed_mps: float,
    wind_vec: ArrayLike | None = None,
    n_iter: int = 4,
) -> tuple[NDArray[np.float64], float]:
    """Iterative time-of-flight ballistic lead solver with optional wind compensation.

    Computes aim point p_lead = p_0 + (v_0 - w) * t_tof where wind w pushes the shell
    by +w * t_tof during flight, so aiming at p_lead makes the shell intercept p_0 + v_0 * t_tof.

    Returns:
        (p_lead, t_tof)
    """
    v_shell = float(shell_speed_mps)
    if v_shell <= 0.0:
        raise ValueError(f"shell_speed_mps must be positive, got {shell_speed_mps}")

    p0 = np.asarray(target_pos, dtype=np.float64)
    v0 = np.asarray(target_vel, dtype=np.float64)
    g = np.asarray(gun_pos, dtype=np.float64)
    w = (
        np.zeros(3, dtype=np.float64)
        if wind_vec is None
        else np.asarray(wind_vec, dtype=np.float64)
    )

    t_tof = float(np.linalg.norm(p0 - g)) / v_shell
    p_lead = p0 + (v0 - w) * t_tof

    for _ in range(max(1, int(n_iter))):
        p_lead = p0 + (v0 - w) * t_tof
        t_tof = float(np.linalg.norm(p_lead - g)) / v_shell

    p_lead = p0 + (v0 - w) * t_tof
    return p_lead, float(t_tof)


def airburst_pk_analytic(
    target_pos: ArrayLike,
    burst_pos: ArrayLike,
    burst_axis: ArrayLike,
    n_sub: int | float,
    cone_radius_m: float,
    target_area_m2: float,
    cone_depth_m: float = 150.0,
) -> float:
    """Geometric AHEAD airburst kill probability (SPEC §5.5).

    Models a forward submunition cloud along burst_axis over axial range [0, cone_depth_m]
    and cross-sectional radius cone_radius_m:
        rho_frag = N_sub / (pi * r_cone^2)
        lambda = rho_frag * A_proj
        P_k = 1 - exp(-lambda)   (0.0 outside the forward cone/disk).
    """
    if n_sub <= 0 or cone_radius_m <= 0.0 or target_area_m2 <= 0.0 or cone_depth_m < 0.0:
        return 0.0

    axis = np.asarray(burst_axis, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12:
        return 0.0
    axis_hat = axis / axis_norm

    rel = np.asarray(target_pos, dtype=np.float64) - np.asarray(burst_pos, dtype=np.float64)
    axial = float(np.dot(rel, axis_hat))
    if axial < -1e-6 or axial > float(cone_depth_m):
        return 0.0

    radial_vec = rel - axial * axis_hat
    radial_dist = float(np.linalg.norm(radial_vec))
    if radial_dist > float(cone_radius_m):
        return 0.0

    rho_frag = float(n_sub) / (math.pi * float(cone_radius_m) ** 2)
    lam = rho_frag * float(target_area_m2)
    return float(1.0 - math.exp(-lam))


def _orthonormal_basis(
    axis_hat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(axis_hat, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(axis_hat, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis_hat, u)
    v /= np.linalg.norm(v)
    return u, v


def _rodrigues_rotate_batch(
    vecs: NDArray[np.float64],
    k_axes: NDArray[np.float64],
    angles: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotate vector(s) around unit axis k_axes (N, 3) by angles (N,) using Rodrigues' formula."""
    ca = np.cos(angles)[:, None]
    sa = np.sin(angles)[:, None]
    k_dot_v = np.sum(k_axes * vecs, axis=-1, keepdims=True)
    return vecs * ca + np.cross(k_axes, vecs) * sa + k_axes * k_dot_v * (1.0 - ca)


def simulate_airburst_mc(
    target_pos: ArrayLike,
    burst_pos_nominal: ArrayLike,
    burst_axis: ArrayLike,
    n_sub: int | float,
    cone_radius_m: float,
    target_area_m2: float,
    sigma_disp_rad: float,
    gun_pos: ArrayLike,
    rng: np.random.Generator,
    n_trials: int = 2000,
    cone_depth_m: float = 150.0,
) -> float:
    """Monte Carlo AHEAD airburst P_k under 2D Gaussian ballistic angular dispersion."""
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}")
    if n_sub <= 0 or cone_radius_m <= 0.0 or target_area_m2 <= 0.0 or cone_depth_m < 0.0:
        return 0.0

    t_pos = np.asarray(target_pos, dtype=np.float64)
    b_nom = np.asarray(burst_pos_nominal, dtype=np.float64)
    g_pos = np.asarray(gun_pos, dtype=np.float64)
    b_axis = np.asarray(burst_axis, dtype=np.float64)

    b_axis_norm = float(np.linalg.norm(b_axis))
    if b_axis_norm <= 1e-12:
        return 0.0
    b_axis_hat = b_axis / b_axis_norm

    nom_vec = b_nom - g_pos
    slant_range = float(np.linalg.norm(nom_vec))
    nom_dir = nom_vec / slant_range if slant_range > 1e-9 else b_axis_hat

    rho_frag = float(n_sub) / (math.pi * float(cone_radius_m) ** 2)
    pk_inside = 1.0 - math.exp(-rho_frag * float(target_area_m2))

    sigma = max(0.0, float(sigma_disp_rad))
    if sigma == 0.0:
        return airburst_pk_analytic(
            t_pos,
            b_nom,
            b_axis_hat,
            n_sub,
            cone_radius_m,
            target_area_m2,
            cone_depth_m=cone_depth_m,
        )

    u, v = _orthonormal_basis(nom_dir)
    du = rng.normal(0.0, sigma, size=n_trials)
    dv = rng.normal(0.0, sigma, size=n_trials)
    # Angular perturbation vector in tangent plane: cross(nom_dir, offset) gives rotation axis
    ang_vec = du[:, None] * u[None, :] + dv[:, None] * v[None, :]
    theta = np.linalg.norm(ang_vec, axis=-1)
    rot_axis_raw = np.cross(nom_dir[None, :], ang_vec)
    rot_norm = np.linalg.norm(rot_axis_raw, axis=-1, keepdims=True)
    safe_denom = np.where(rot_norm > 1e-12, rot_norm, 1.0)
    safe_axis = np.where(rot_norm > 1e-12, rot_axis_raw / safe_denom, u[None, :])

    dirs = _rodrigues_rotate_batch(np.broadcast_to(nom_dir, (n_trials, 3)), safe_axis, theta)
    axes = _rodrigues_rotate_batch(np.broadcast_to(b_axis_hat, (n_trials, 3)), safe_axis, theta)

    burst_positions = g_pos[None, :] + slant_range * dirs
    rel = t_pos[None, :] - burst_positions
    axial = np.sum(rel * axes, axis=-1)
    # Compensate geometric sphere sagitta R*(1 - cos(theta)) when burst_pos_nominal == target_pos
    sagitta = np.maximum(0.0, -np.sum((b_nom[None, :] - burst_positions) * axes, axis=-1))
    radial_vec = rel - axial[:, None] * axes
    radial_dist = np.linalg.norm(radial_vec, axis=-1)

    in_cone = (
        (axial + sagitta >= -1e-6)
        & (axial <= float(cone_depth_m))
        & (radial_dist <= float(cone_radius_m))
    )
    return float(np.mean(np.where(in_cone, pk_inside, 0.0)))


_CONE_DEPTH_M: float = 150.0
_TRACK_COAST_TIMEOUT_S: float = 0.5
_STANDOFF_MAX_M: float = 25.0
_SLEW_MIN_TOL_RAD: float = 0.02
_MIN_TARGET_AREA_M2: float = 0.05


@dataclass
class _ScheduledBurst:
    """In-flight SHORAD AHEAD airburst scheduled to detonate at ``burst_t``."""

    shorad_slot: int
    track_id: int
    burst_t: float
    burst_pos: NDArray[np.float64]
    burst_axis: NDArray[np.float64]
    n_sub: int
    cone_radius_m: float
    cone_depth_m: float


def _resolve_mean_wind(ctx: Any) -> NDArray[np.float64]:
    """Extract ENU mean wind vector (m/s) from ctx.wind_field or scenario.wind."""
    wind_field = getattr(ctx, "wind_field", None)
    if wind_field is not None and hasattr(wind_field, "mean_wind"):
        cfg = getattr(wind_field, "cfg", None)
        if cfg is None or bool(getattr(cfg, "enabled", True)):
            mw = np.asarray(wind_field.mean_wind, dtype=np.float64)
            if mw.shape == (3,):
                return mw
    compiled = getattr(ctx, "compiled", None)
    scenario = getattr(compiled, "scenario", None)
    wcfg = getattr(scenario, "wind", None)
    if wcfg is not None and bool(getattr(wcfg, "enabled", False)):
        if hasattr(wcfg, "mean_wind_mps"):
            mw_raw = wcfg.mean_wind_mps
            z = float(mw_raw[2]) if len(mw_raw) > 2 else 0.0
            return np.array([float(mw_raw[0]), float(mw_raw[1]), z], dtype=np.float64)
        mxy = wcfg.mean_xy_mps
        return np.array([float(mxy[0]), float(mxy[1]), 0.0], dtype=np.float64)
    return np.zeros(3, dtype=np.float64)


def _perturb_direction(
    nom_dir: NDArray[np.float64],
    sigma_rad: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Apply 2D tangent-plane Gaussian angular dispersion around unit vector ``nom_dir``."""
    if sigma_rad <= 0.0:
        return nom_dir
    u, v = _orthonormal_basis(nom_dir)
    du = float(rng.normal(0.0, sigma_rad))
    dv = float(rng.normal(0.0, sigma_rad))
    ang_vec = du * u + dv * v
    theta = float(np.linalg.norm(ang_vec))
    if theta <= 1e-12:
        return nom_dir
    rot_axis = np.cross(nom_dir, ang_vec)
    rot_norm = float(np.linalg.norm(rot_axis))
    if rot_norm <= 1e-12:
        return nom_dir
    k = rot_axis / rot_norm
    ca = math.cos(theta)
    sa = math.sin(theta)
    out = nom_dir * ca + np.cross(k, nom_dir) * sa + k * float(np.dot(k, nom_dir)) * (1.0 - ca)
    out_norm = float(np.linalg.norm(out))
    return out / out_norm if out_norm > 1e-12 else nom_dir


class ShoradSystem:
    """50 Hz SHORAD turret slew, servo jitter, wind-corrected lead, and airburst resolution."""

    def __init__(self, compiled: CompiledScenario | None = None) -> None:
        self._compiled_id: int | None = None
        self._shorad_slots: tuple[int, ...] = ()
        self._shorad_configs: dict[int, ShoradConfig] = {}
        self._mast_heights: dict[int, float] = {}

        self._turret_az: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._turret_el: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._jitter_az: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._jitter_el: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._target_track: NDArray[np.int32] = np.full(MAX_SLOTS, -1, dtype=np.int32)
        self._last_track_pos: NDArray[np.float64] = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
        self._last_track_vel: NDArray[np.float64] = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
        self._last_track_t: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._last_seen_cooldown: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)
        self._pending_bursts: list[_ScheduledBurst] = []

        if compiled is not None:
            self._configure(compiled)

    def _configure(self, compiled: CompiledScenario) -> None:
        slots_list: list[int] = []
        configs: dict[int, ShoradConfig] = {}
        masts: dict[int, float] = {}

        ent_masts: dict[int, float] = {}
        for ent in getattr(compiled, "entities", ()):
            sc = getattr(ent, "site_config", None)
            if sc is not None:
                ent_masts[int(ent.slot)] = float(sc.mast_height_m)

        compiled_slots = tuple(getattr(compiled, "shorad_slots", ()) or ())
        compiled_cfgs = dict(getattr(compiled, "shorad_configs", {}) or {})
        if compiled_slots and compiled_cfgs:
            for slot in compiled_slots:
                cfg = compiled_cfgs.get(int(slot))
                if cfg is not None and cfg.enabled:
                    s_int = int(slot)
                    slots_list.append(s_int)
                    configs[s_int] = cfg
                    masts[s_int] = ent_masts.get(s_int, 4.0)
        else:
            for ent in getattr(compiled, "entities", ()):
                sc = getattr(ent, "site_config", None)
                if sc is not None and sc.shorad is not None and sc.shorad.enabled:
                    s_int = int(ent.slot)
                    slots_list.append(s_int)
                    configs[s_int] = sc.shorad
                    masts[s_int] = float(sc.mast_height_m)

        self._shorad_slots = tuple(slots_list)
        self._shorad_configs = configs
        self._mast_heights = masts
        self._compiled_id = id(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        """Deterministically reset turret angles, pending tracks, and scheduled bursts."""
        if ctx.compiled is not None and self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)

        self._turret_az.fill(0.0)
        self._turret_el.fill(0.0)
        self._jitter_az.fill(0.0)
        self._jitter_el.fill(0.0)
        self._target_track.fill(-1)
        self._last_track_pos.fill(0.0)
        self._last_track_vel.fill(0.0)
        self._last_track_t.fill(0.0)
        self._last_seen_cooldown.fill(0.0)
        self._pending_bursts.clear()

        if not self._shorad_slots:
            return
        state = ctx.state
        for slot in self._shorad_slots:
            self._turret_az[slot] = float(wrap_pi(float(state.rpy[slot, 2])))
            self._turret_el[slot] = float(state.rpy[slot, 1])
            self._last_seen_cooldown[slot] = float(state.cooldown_s[slot])

    def build_effector_views(self, ctx: EpisodeContext) -> list[EffectorView]:
        """Build truth-isolated EffectorViews (kind='SHORAD') for active SHORAD sites."""
        if ctx.compiled is not None and self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        if not self._shorad_slots:
            return []

        state = ctx.state
        in_flight_by_slot: dict[int, dict[int, int]] = {}
        for burst in self._pending_bursts:
            per_track = in_flight_by_slot.setdefault(burst.shorad_slot, {})
            per_track[burst.track_id] = per_track.get(burst.track_id, 0) + 1
        for slot in self._shorad_slots:
            tid = int(self._target_track[slot])
            if tid >= 0:
                per_track = in_flight_by_slot.setdefault(slot, {})
                per_track[tid] = per_track.get(tid, 0) + 1

        views: list[EffectorView] = []
        for slot in self._shorad_slots:
            if not (state.alive[slot] and state.active[slot]):
                continue
            scfg = self._shorad_configs[slot]
            cd = float(state.cooldown_s[slot])
            if int(self._target_track[slot]) >= 0 and cd <= 0.0:
                cd = 0.05
            views.append(
                build_effector_view(
                    slot=slot,
                    kind="SHORAD",
                    pos=state.pos[slot],
                    ammo=int(state.ammo[slot]),
                    cooldown_s=cd,
                    r_min_m=float(scfg.r_min_m),
                    r_max_m=float(scfg.r_max_m),
                    alt_min_m=float(scfg.alt_min_m),
                    alt_max_m=float(scfg.alt_max_m),
                    in_flight_by_track=in_flight_by_slot.get(slot, {}),
                )
            )
        return views

    def handle_orders(self, ctx: EpisodeContext, orders: Sequence[LaunchOrder]) -> None:
        """Consume fire-control LaunchOrders targeting SHORAD slots and initiate slew."""
        if ctx.compiled is not None and self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        if not self._shorad_slots or not orders:
            return

        shorad_orders = [o for o in orders if int(o.effector_slot) in self._shorad_configs]
        if not shorad_orders:
            return

        pic = ctx.picture_visible
        if pic.track_id.shape[0] == 0:
            return

        pos_ext, vel_ext = pic.extrapolate(ctx.t)
        track_idx_map = {int(tid): i for i, tid in enumerate(pic.track_id)}
        state = ctx.state

        for order in shorad_orders:
            slot = int(order.effector_slot)
            if not (state.alive[slot] and state.active[slot]):
                continue
            if int(state.ammo[slot]) <= 0 or float(state.cooldown_s[slot]) > 0.0:
                continue
            cur_tid = int(self._target_track[slot])
            if cur_tid >= 0 and cur_tid != int(order.track_id):
                continue
            ti = track_idx_map.get(int(order.track_id))
            if ti is None:
                continue
            self._target_track[slot] = int(order.track_id)
            self._last_track_pos[slot] = pos_ext[ti]
            self._last_track_vel[slot] = vel_ext[ti]
            self._last_track_t[slot] = float(ctx.t)

    def _resolve_due_bursts(self, ctx: EpisodeContext, t_now: float) -> None:
        if not self._pending_bursts:
            return
        due: list[_ScheduledBurst] = []
        remaining: list[_ScheduledBurst] = []
        for burst in self._pending_bursts:
            if t_now >= burst.burst_t - 1e-9:
                due.append(burst)
            else:
                remaining.append(burst)
        self._pending_bursts = remaining
        if not due:
            return

        state = ctx.state
        active_red = np.flatnonzero(
            state.allocated & state.alive & state.active & (state.team == int(Team.RED))
        )
        red_list = [int(s) for s in active_red]

        for burst in due:
            killed_slots: list[int] = []
            best_in_cone_slot: int | None = None
            best_in_cone_dist = float("inf")
            max_pk = 0.0

            for rslot in red_list:
                if not (state.alive[rslot] and state.active[rslot]):
                    continue
                r_body = float(state.bounding_radius_m[rslot])
                target_area = max(_MIN_TARGET_AREA_M2, math.pi * (r_body * r_body))
                pk = airburst_pk_analytic(
                    target_pos=state.pos[rslot],
                    burst_pos=burst.burst_pos,
                    burst_axis=burst.burst_axis,
                    n_sub=burst.n_sub,
                    cone_radius_m=burst.cone_radius_m,
                    target_area_m2=target_area,
                    cone_depth_m=burst.cone_depth_m,
                )
                if pk <= 0.0:
                    continue
                if pk > max_pk:
                    max_pk = pk
                dist = float(np.linalg.norm(state.pos[rslot] - burst.burst_pos))
                if dist < best_in_cone_dist:
                    best_in_cone_dist = dist
                    best_in_cone_slot = rslot
                if float(ctx.rng.endgame.random()) < pk:
                    state.alive[rslot] = False
                    state.active[rslot] = False
                    state.hp[rslot] = np.float32(0.0)
                    killed_slots.append(rslot)

            other_slot = killed_slots[0] if killed_slots else best_in_cone_slot
            ctx.events.emit(
                EventType.SHORAD_BURST,
                t=t_now,
                tick=int(ctx.tick),
                slot=int(burst.shorad_slot),
                other=other_slot,
                track_id=int(burst.track_id),
                burst_pos=burst.burst_pos.tolist(),
                n_sub=int(burst.n_sub),
                cone_radius_m=float(burst.cone_radius_m),
                max_pk=float(max_pk),
            )
            for kslot in killed_slots:
                ctx.events.emit(
                    EventType.ENTITY_DESTROYED,
                    t=t_now,
                    tick=int(ctx.tick),
                    slot=int(kslot),
                    other=int(burst.shorad_slot),
                    cause="SHORAD_BURST",
                )

    def step_and_resolve(self, ctx: EpisodeContext) -> None:
        """Advance 50 Hz SHORAD slew, jitter, firing, and evaluate due airbursts."""
        if ctx.compiled is not None and self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        if not self._shorad_slots:
            return

        state = ctx.state
        t_now = float(ctx.t)
        sim_cfg = getattr(getattr(ctx.compiled, "scenario", None), "sim", None)
        dt = float(sim_cfg.dt) if sim_cfg is not None else 0.02

        # 1. Tick SHORAD cooldowns if Stage 6 (StaticSitePlatform) did not already tick them
        for slot in self._shorad_slots:
            if not (state.alive[slot] and state.active[slot]):
                self._target_track[slot] = -1
                continue
            cur_cd = float(state.cooldown_s[slot])
            prev_cd = float(self._last_seen_cooldown[slot])
            if cur_cd > 0.0:
                if cur_cd < prev_cd - 1e-6:
                    self._last_seen_cooldown[slot] = cur_cd
                else:
                    new_cd = max(0.0, cur_cd - dt)
                    state.cooldown_s[slot] = np.float32(new_cd)
                    self._last_seen_cooldown[slot] = new_cd
            else:
                self._last_seen_cooldown[slot] = 0.0

        # 2. Resolve any airbursts whose programmed TOF has elapsed
        self._resolve_due_bursts(ctx, t_now)

        # 3. Advance turret slew & servo jitter, check readiness/LOS, and fire bursts
        has_active_task = any(
            int(self._target_track[s]) >= 0 and state.alive[s] and state.active[s]
            for s in self._shorad_slots
        )
        if not has_active_task:
            return

        pic = ctx.picture_visible
        track_idx_map: dict[int, int] = {}
        pos_ext = np.zeros((0, 3), dtype=np.float64)
        vel_ext = np.zeros((0, 3), dtype=np.float64)
        if pic.track_id.shape[0] > 0:
            pos_ext, vel_ext = pic.extrapolate(t_now)
            track_idx_map = {int(tid): i for i, tid in enumerate(pic.track_id)}

        mean_wind = _resolve_mean_wind(ctx)
        terrain = getattr(ctx.compiled, "terrain", None)
        viewsheds = getattr(ctx.compiled, "viewsheds", None)
        vs_grids = getattr(viewsheds, "grids", None)

        for slot in self._shorad_slots:
            tid = int(self._target_track[slot])
            if tid < 0 or not (state.alive[slot] and state.active[slot]):
                continue

            ti = track_idx_map.get(tid)
            if ti is not None:
                pos_est = pos_ext[ti].copy()
                vel_est = vel_ext[ti].copy()
                self._last_track_pos[slot] = pos_est
                self._last_track_vel[slot] = vel_est
                self._last_track_t[slot] = t_now
            else:
                dt_coast = t_now - float(self._last_track_t[slot])
                if dt_coast > _TRACK_COAST_TIMEOUT_S:
                    self._target_track[slot] = -1
                    continue
                pos_est = self._last_track_pos[slot] + self._last_track_vel[slot] * max(
                    0.0, dt_coast
                )
                vel_est = self._last_track_vel[slot].copy()

            scfg = self._shorad_configs[slot]
            mast_h = self._mast_heights.get(slot, 0.0)
            gun_pos = np.array(
                [state.pos[slot, 0], state.pos[slot, 1], state.pos[slot, 2] + mast_h],
                dtype=np.float64,
            )

            p_lead_nom, t_tof = ballistic_lead_point(
                target_pos=pos_est,
                target_vel=vel_est,
                gun_pos=gun_pos,
                shell_speed_mps=float(scfg.muzzle_speed_mps),
                wind_vec=mean_wind,
            )
            aim_vec = p_lead_nom - gun_pos
            aim_horiz = math.hypot(float(aim_vec[0]), float(aim_vec[1]))
            des_az = math.atan2(float(aim_vec[1]), float(aim_vec[0]))
            des_el = math.atan2(float(aim_vec[2]), max(aim_horiz, 1e-6))

            cur_az = float(self._turret_az[slot])
            cur_el = float(self._turret_el[slot])
            d_az = float(wrap_pi(des_az - cur_az))
            d_el = des_el - cur_el
            ang_err = math.hypot(d_az, d_el)
            max_step = float(scfg.slew_rate_rad_s) * dt

            if ang_err <= max_step:
                cur_az = des_az
                cur_el = des_el
                ang_err = 0.0
            else:
                frac = max_step / ang_err
                cur_az = float(wrap_pi(cur_az + d_az * frac))
                cur_el = float(np.clip(cur_el + d_el * frac, -0.25 * math.pi, 0.49 * math.pi))
                ang_err = math.hypot(float(wrap_pi(des_az - cur_az)), des_el - cur_el)

            self._turret_az[slot] = cur_az
            self._turret_el[slot] = cur_el

            jitter_std = float(scfg.servo_jitter_rad)
            if jitter_std > 0.0:
                j_az = float(ctx.rng.endgame.normal(0.0, jitter_std))
                j_el = float(ctx.rng.endgame.normal(0.0, jitter_std))
            else:
                j_az = 0.0
                j_el = 0.0
            self._jitter_az[slot] = j_az
            self._jitter_el[slot] = j_el

            barrel_az = float(wrap_pi(cur_az + j_az))
            barrel_el = float(np.clip(cur_el + j_el, -0.25 * math.pi, 0.49 * math.pi))
            state.rpy[slot, 0] = 0.0
            state.rpy[slot, 1] = barrel_el
            state.rpy[slot, 2] = barrel_az

            slew_tol = max(_SLEW_MIN_TOL_RAD, 3.0 * jitter_std)
            if ang_err > slew_tol:
                continue
            if int(state.ammo[slot]) <= 0 or float(state.cooldown_s[slot]) > 0.0:
                continue

            slant_r = float(np.linalg.norm(pos_est - state.pos[slot]))
            if slant_r < float(scfg.r_min_m) or slant_r > float(scfg.r_max_m):
                self._target_track[slot] = -1
                continue

            if terrain is not None and hasattr(terrain, "elevation"):
                alt_agl = float(pos_est[2]) - float(
                    terrain.elevation(float(pos_est[0]), float(pos_est[1]))
                )
                if alt_agl < float(scfg.alt_min_m) or alt_agl > float(scfg.alt_max_m):
                    self._target_track[slot] = -1
                    continue

            if viewsheds is not None and (vs_grids is None or slot in vs_grids):
                if not bool(
                    viewsheds.visible(
                        slot, float(pos_est[0]), float(pos_est[1]), float(pos_est[2])
                    )
                ):
                    self._target_track[slot] = -1
                    continue
            elif terrain is not None and not bool(
                los_dda(terrain, gun_pos, pos_est, step_m=25.0)
            ):
                self._target_track[slot] = -1
                continue

            # Fire AHEAD programmable airburst
            ce = math.cos(barrel_el)
            barrel_dir = np.array(
                [ce * math.cos(barrel_az), ce * math.sin(barrel_az), math.sin(barrel_el)],
                dtype=np.float64,
            )
            shot_dir = _perturb_direction(
                barrel_dir, float(scfg.dispersion_rad), ctx.rng.endgame
            )

            v_shell = float(scfg.muzzle_speed_mps)
            nom_range = float(np.linalg.norm(p_lead_nom - gun_pos))
            standoff_m = min(_STANDOFF_MAX_M, 0.2 * nom_range)
            burst_range = max(1.0, nom_range - standoff_m)
            t_burst_tof = max(dt, burst_range / v_shell)
            burst_t = t_now + t_burst_tof
            burst_pos = gun_pos + burst_range * shot_dir + mean_wind * t_burst_tof
            burst_axis = v_shell * shot_dir + mean_wind
            cone_radius_m = _CONE_DEPTH_M * math.tan(float(scfg.cone_half_angle_rad))

            self._pending_bursts.append(
                _ScheduledBurst(
                    shorad_slot=slot,
                    track_id=tid,
                    burst_t=burst_t,
                    burst_pos=burst_pos,
                    burst_axis=burst_axis,
                    n_sub=int(scfg.n_submunitions),
                    cone_radius_m=float(cone_radius_m),
                    cone_depth_m=_CONE_DEPTH_M,
                )
            )
            state.ammo[slot] = max(0, int(state.ammo[slot]) - 1)
            state.cooldown_s[slot] = np.float32(scfg.cooldown_s)
            self._last_seen_cooldown[slot] = float(state.cooldown_s[slot])
            self._target_track[slot] = -1


__all__ = [
    "ShoradSystem",
    "airburst_pk_analytic",
    "ballistic_lead_point",
    "simulate_airburst_mc",
]
