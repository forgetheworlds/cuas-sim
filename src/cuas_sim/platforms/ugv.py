"""GROUND_WHEELED & GROUND_TRACKED UGV platform models (SPEC §4.1, M4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.registries import register_platform
from cuas_sim.core.state import MAX_SLOTS, PlatformType, WorldState
from cuas_sim.terrain.traversability import TraversabilityGrid, compute_traversability

_PI: float = math.pi
_TWO_PI: float = 2.0 * math.pi
_IMPASSABLE_COST: float = 1e9
_TRAV_CACHE_MAX: int = 16
_TRAV_CACHE: dict[tuple[str, float, bool], TraversabilityGrid] = {}


@dataclass(frozen=True)
class UgvParams:
    """Notional 2D ground mobility parameters for wheeled & tracked UGVs."""

    is_tracked: bool = False
    chassis_height_m: float = 0.5  # notional ground-clearance/CG height above terrain [m]
    wheelbase_m: float = 2.8  # notional wheeled bicycle wheelbase [m]
    max_steer_rad: float = math.radians(32.0)  # notional max front steering angle [rad]
    max_steer_rate_rad_s: float = math.radians(90.0)  # notional steering actuator rate [rad/s]
    psi_dot_max_rad_s: float = math.radians(90.0)  # notional tracked pivot yaw rate [rad/s]
    v_max_mps: float = 22.0  # notional max flat-ground speed [m/s]
    accel_max_mps2: float = 3.5  # notional max longitudinal acceleration [m/s^2]
    decel_max_mps2: float = 6.0  # notional max braking deceleration [m/s^2]
    max_slope_deg: float = 25.0  # notional climb limit [deg]
    k_psi: float = 2.5  # notional heading proportional gain [1/s]
    k_v: float = 2.0  # notional speed tracking gain [1/s]
    energy_burn_idle_per_s: float = 0.0001  # notional avionics/idle draw [1/s]
    energy_burn_move_per_s: float = 0.0008  # notional drivetrain full-speed draw [1/s]


DEFAULT_WHEELED_UGV_PARAMS = UgvParams(
    is_tracked=False,
    v_max_mps=22.0,  # notional
    accel_max_mps2=3.5,  # notional
    decel_max_mps2=6.0,  # notional
    max_slope_deg=25.0,  # notional
    k_psi=2.5,  # notional
    k_v=2.0,  # notional
    energy_burn_move_per_s=0.0008,  # notional
)

DEFAULT_TRACKED_UGV_PARAMS = UgvParams(
    is_tracked=True,
    v_max_mps=15.0,  # notional
    accel_max_mps2=4.0,  # notional
    decel_max_mps2=7.0,  # notional
    max_slope_deg=35.0,  # notional
    k_psi=3.0,  # notional
    k_v=2.5,  # notional
    energy_burn_move_per_s=0.0010,  # notional
)


@dataclass
class UgvActuatorState:
    """Per-slot steering actuator state for wheeled bicycle kinematics."""

    steer_angle: NDArray[np.float64]

    @classmethod
    def create(cls, n_slots: int = MAX_SLOTS) -> UgvActuatorState:
        return cls(steer_angle=np.zeros(n_slots, dtype=np.float64))

    def reset(self) -> None:
        self.steer_angle.fill(0.0)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _eval_terrain_scalar(terrain: Any, x: float, y: float) -> float:
    """Query scalar terrain elevation ASL (m) across provider/callable interfaces."""
    if terrain is None:
        return 0.0
    if hasattr(terrain, "elevation"):
        return float(terrain.elevation(x, y))
    if callable(terrain):
        return float(terrain(x, y))
    if hasattr(terrain, "elevation_array"):
        return float(terrain.elevation_array(np.array([x]), np.array([y]))[0])
    raise TypeError(f"Unsupported terrain object: {type(terrain)!r}")


def _eval_surface_normal(terrain: Any, x: float, y: float) -> tuple[float, float, float]:
    """Query unit upward ENU terrain surface normal at (x, y)."""
    if terrain is None:
        return (0.0, 0.0, 1.0)
    if hasattr(terrain, "surface_normal"):
        n = terrain.surface_normal(x, y)
        nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    else:
        eps = 0.5
        dz_dx = (
            _eval_terrain_scalar(terrain, x + eps, y) - _eval_terrain_scalar(terrain, x - eps, y)
        ) / (2.0 * eps)
        dz_dy = (
            _eval_terrain_scalar(terrain, x, y + eps) - _eval_terrain_scalar(terrain, x, y - eps)
        ) / (2.0 * eps)
        nx, ny, nz = -dz_dx, -dz_dy, 1.0

    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm <= 1e-12:
        return (0.0, 0.0, 1.0)
    inv_norm = 1.0 / norm
    nx *= inv_norm
    ny *= inv_norm
    nz *= inv_norm
    if nz < 1e-6:
        nz = 1e-6
        renorm = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
        nx *= renorm
        ny *= renorm
        nz *= renorm
    return (nx, ny, nz)


def _resolve_traversability(
    terrain: Any,
    traversability: TraversabilityGrid | None,
    p: UgvParams,
) -> TraversabilityGrid | None:
    """Return supplied TraversabilityGrid or lazily build/cache one for TerrainProvider."""
    if traversability is not None:
        return traversability
    if terrain is None or not (hasattr(terrain, "bounds") and hasattr(terrain, "elevation_array")):
        return None

    t_key = str(terrain.terrain_hash()) if hasattr(terrain, "terrain_hash") else str(id(terrain))
    cache_key = (t_key, float(p.max_slope_deg), bool(p.is_tracked))
    cached = _TRAV_CACHE.get(cache_key)
    if cached is not None:
        return cached

    w_lim = p.max_slope_deg if not p.is_tracked else min(25.0, p.max_slope_deg)
    t_lim = p.max_slope_deg if p.is_tracked else max(35.0, p.max_slope_deg)
    grid = compute_traversability(
        terrain,
        grid_res_m=25.0,
        max_wheeled_slope_deg=w_lim,
        max_tracked_slope_deg=t_lim,
    )
    if len(_TRAV_CACHE) >= _TRAV_CACHE_MAX:
        _TRAV_CACHE.clear()
    _TRAV_CACHE[cache_key] = grid
    return grid


def _sample_cost_and_slope(
    x: float,
    y: float,
    terrain: Any,
    trav: TraversabilityGrid | None,
    p: UgvParams,
) -> tuple[float, float]:
    """Sample `(traversal_cost, slope_deg)` at ENU `(x, y)`."""
    if trav is not None:
        return trav.sample_cost_and_slope(x, y, tracked=p.is_tracked)
    if terrain is None:
        return (1.0, 0.0)
    _, _, nz = _eval_surface_normal(terrain, x, y)
    slope_deg = math.degrees(math.acos(_clamp(nz, -1.0, 1.0)))
    if slope_deg > p.max_slope_deg:
        return (math.inf, slope_deg)
    lim = max(float(p.max_slope_deg), 1e-6)
    cost = 1.0 + 2.0 * (slope_deg / lim) ** 2
    return (cost, slope_deg)


def _orient_to_surface_normal(
    nx: float,
    ny: float,
    nz: float,
    psi: float,
) -> tuple[float, float]:
    """Compute `(roll_phi, pitch_theta)` aligning Rz(psi)@Ry(-theta)@Rx(phi) Z-axis to `n`."""
    cpsi = math.cos(psi)
    spsi = math.sin(psi)
    n_fwd = cpsi * nx + spsi * ny
    n_left = -spsi * nx + cpsi * ny
    theta = math.atan2(-n_fwd, nz)
    phi = math.atan2(-n_left, math.hypot(n_fwd, nz))
    return phi, theta


def step_ugv(
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    rpy: NDArray[np.float64],
    speed: NDArray[np.float64],
    load_factor_g: NDArray[np.float64],
    energy: NDArray[np.float32],
    terrain_contact: NDArray[np.bool_],
    intent_heading_rad: NDArray[np.float64],
    intent_speed_mps: NDArray[np.float64],
    idx: NDArray[np.intp],
    dt: float,
    terrain: Any = None,
    traversability: TraversabilityGrid | None = None,
    steer_angle: NDArray[np.float64] | None = None,
    prev_pos: NDArray[np.float64] | None = None,
    params: UgvParams | None = None,
) -> None:
    """Pure array UGV kernel for GROUND_WHEELED (bicycle) and GROUND_TRACKED (diff-drive).

    Clamps `z = terrain.elevation(x, y) + chassis_height_m`, aligns `(roll, pitch)`
    to `terrain.surface_normal(x, y)` at heading `psi`, scales speed by `1 / cost`,
    arrests forward motion at impassable cliffs, and never sets `terrain_contact`.
    """
    _ = terrain_contact
    if idx.size == 0 or dt <= 0.0:
        return

    p = DEFAULT_WHEELED_UGV_PARAMS if params is None else params
    trav = _resolve_traversability(terrain, traversability, p)
    is_tracked = bool(p.is_tracked)
    chassis_h = float(p.chassis_height_m)
    wheelbase = max(float(p.wheelbase_m), 1e-3)
    max_steer = float(p.max_steer_rad)
    max_dsteer = float(p.max_steer_rate_rad_s) * dt
    psi_dot_max = float(p.psi_dot_max_rad_s)
    v_max = float(p.v_max_mps)
    dv_acc_max = float(p.accel_max_mps2) * dt
    dv_dec_max = float(p.decel_max_mps2) * dt
    max_slope = float(p.max_slope_deg)
    k_psi = float(p.k_psi)
    k_v = float(p.k_v)
    burn_idle = float(p.energy_burn_idle_per_s)
    burn_move = float(p.energy_burn_move_per_s)
    inv_vmax = 1.0 / max(v_max, 1e-6)

    for k in idx.tolist():
        x_now = float(pos[k, 0])
        y_now = float(pos[k, 1])
        z_now = float(pos[k, 2])
        if prev_pos is not None:
            prev_pos[k, 0] = x_now
            prev_pos[k, 1] = y_now
            prev_pos[k, 2] = z_now

        psi = float(rpy[k, 2])
        v = float(speed[k])
        if v < 0.0:
            v = 0.0
        e = float(energy[k])
        has_energy = e > 0.0

        cost_here, slope_here = _sample_cost_and_slope(x_now, y_now, terrain, trav, p)
        passable_here = (
            math.isfinite(cost_here) and cost_here < _IMPASSABLE_COST and slope_here <= max_slope
        )
        trav_factor = min(1.0, 1.0 / max(cost_here, 1e-6)) if passable_here else 0.0

        # 1. Heading & turning kinematics
        psi_cmd = float(wrap_pi(float(intent_heading_rad[k])))
        psi_err = float(wrap_pi(psi_cmd - psi))

        if is_tracked:
            psi_dot = _clamp(k_psi * psi_err, -psi_dot_max, psi_dot_max)
            abs_err = abs(psi_err)
            turn_scale = (
                1.0 if abs_err <= 0.5 else max(0.15, math.cos(0.5 * min(abs_err, _PI)))
            )
        else:
            psi_dot_cmd = k_psi * psi_err
            delta_cmd = _clamp(
                math.atan2(psi_dot_cmd * wheelbase, max(v, 0.5)),
                -max_steer,
                max_steer,
            )
            if steer_angle is not None:
                delta_cur = float(steer_angle[k])
                delta_new = _clamp(
                    delta_cur + _clamp(delta_cmd - delta_cur, -max_dsteer, max_dsteer),
                    -max_steer,
                    max_steer,
                )
                steer_angle[k] = delta_new
            else:
                delta_new = delta_cmd
            psi_dot = (v / wheelbase) * math.tan(delta_new)
            turn_scale = 1.0

        psi_mid = float(wrap_pi(psi + 0.5 * psi_dot * dt))
        psi_new = float(wrap_pi(psi + psi_dot * dt))

        # 2. Longitudinal speed update scaled by 1 / traversability.cost
        v_cmd = _clamp(float(intent_speed_mps[k]), 0.0, v_max)
        v_des = v_cmd * trav_factor * turn_scale if has_energy else 0.0
        dv_cmd = _clamp(k_v * (v_des - v) * dt, -dv_dec_max, dv_acc_max)
        v_cand = max(0.0, v + dv_cmd)
        if not passable_here:
            v_cand = 0.0

        # 3. Candidate 2D step projected along local terrain slope
        nx_c, ny_c, nz_c = _eval_surface_normal(terrain, x_now, y_now)
        _, theta_c = _orient_to_surface_normal(nx_c, ny_c, nz_c, psi_mid)
        ds_xy = 0.5 * (v + v_cand) * dt * math.cos(theta_c)
        x_cand = x_now + ds_xy * math.cos(psi_mid)
        y_cand = y_now + ds_xy * math.sin(psi_mid)

        # 4. Cliff masking: arrest forward motion cleanly along impassable boundaries
        cost_next, slope_next = _sample_cost_and_slope(x_cand, y_cand, terrain, trav, p)
        passable_next = (
            math.isfinite(cost_next) and cost_next < _IMPASSABLE_COST and slope_next <= max_slope
        )
        if passable_next or ds_xy <= 1e-12:
            x_new, y_new = x_cand, y_cand
            v_new = v_cand
            blocked = False
        else:
            x_new, y_new = x_now, y_now
            v_new = 0.0
            blocked = True

        # 5. Terrain clamping & surface-normal orientation
        z_new = _eval_terrain_scalar(terrain, x_new, y_new) + chassis_h
        nx_n, ny_n, nz_n = _eval_surface_normal(terrain, x_new, y_new)
        phi_new, theta_new = _orient_to_surface_normal(nx_n, ny_n, nz_n, psi_new)

        if blocked or v_new <= 1e-12:
            vx, vy, vz = 0.0, 0.0, 0.0
        else:
            cth_n = math.cos(theta_new)
            vx = v_new * cth_n * math.cos(psi_new)
            vy = v_new * cth_n * math.sin(psi_new)
            vz = v_new * math.sin(theta_new)

        # 6. Energy burn
        if has_energy:
            burn = (burn_idle + burn_move * (v_new * inv_vmax)) * dt
            e_new = max(0.0, e - burn)
        else:
            e_new = 0.0

        pos[k, 0] = x_new
        pos[k, 1] = y_new
        pos[k, 2] = z_new
        vel[k, 0] = vx
        vel[k, 1] = vy
        vel[k, 2] = vz
        rpy[k, 0] = phi_new
        rpy[k, 1] = theta_new
        rpy[k, 2] = psi_new
        speed[k] = v_new
        load_factor_g[k] = 1.0
        energy[k] = np.float32(e_new)


def _sync_nav_state(state: WorldState, idx: NDArray[np.intp]) -> None:
    """Update nav_pos/nav_vel (track truth if GNSS nominal; preserve drift if jammed)."""
    delta_pos = state.pos[idx] - state.prev_pos[idx]
    jammed = state.gnss_jammed[idx]
    state.nav_pos[idx] = np.where(
        jammed[:, None],
        state.nav_pos[idx] + delta_pos,
        state.pos[idx],
    )
    state.nav_vel[idx] = state.vel[idx]


@register_platform(PlatformType.GROUND_WHEELED)
@dataclass
class WheeledUgvPlatform:
    """Registered GROUND_WHEELED mobility model (2D bicycle + terrain clamping)."""

    params: UgvParams = field(default_factory=lambda: DEFAULT_WHEELED_UGV_PARAMS)
    actuator_state: UgvActuatorState = field(default_factory=UgvActuatorState.create)

    def reset(self) -> None:
        """Reset per-slot internal steering state for a new episode."""
        self.actuator_state.reset()

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
        traversability: TraversabilityGrid | None = None,
    ) -> None:
        """Advance all active GROUND_WHEELED slots in `idx` by `dt` seconds."""
        _ = wind
        if idx.size == 0:
            return
        state.prev_pos[idx] = state.pos[idx]
        step_ugv(
            pos=state.pos,
            vel=state.vel,
            rpy=state.rpy,
            speed=state.speed,
            load_factor_g=state.load_factor_g,
            energy=state.energy,
            terrain_contact=state.terrain_contact,
            intent_heading_rad=intent.heading_rad,
            intent_speed_mps=intent.speed_mps,
            idx=idx,
            dt=dt,
            terrain=terrain,
            traversability=traversability,
            steer_angle=self.actuator_state.steer_angle,
            prev_pos=None,
            params=self.params,
        )
        _sync_nav_state(state, idx)


@register_platform(PlatformType.GROUND_TRACKED)
@dataclass
class TrackedUgvPlatform:
    """Registered GROUND_TRACKED mobility model (differential-drive + terrain clamping)."""

    params: UgvParams = field(default_factory=lambda: DEFAULT_TRACKED_UGV_PARAMS)
    actuator_state: UgvActuatorState = field(default_factory=UgvActuatorState.create)

    def reset(self) -> None:
        """Reset per-slot internal actuator state for a new episode."""
        self.actuator_state.reset()

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
        traversability: TraversabilityGrid | None = None,
    ) -> None:
        """Advance all active GROUND_TRACKED slots in `idx` by `dt` seconds."""
        _ = wind
        if idx.size == 0:
            return
        state.prev_pos[idx] = state.pos[idx]
        step_ugv(
            pos=state.pos,
            vel=state.vel,
            rpy=state.rpy,
            speed=state.speed,
            load_factor_g=state.load_factor_g,
            energy=state.energy,
            terrain_contact=state.terrain_contact,
            intent_heading_rad=intent.heading_rad,
            intent_speed_mps=intent.speed_mps,
            idx=idx,
            dt=dt,
            terrain=terrain,
            traversability=traversability,
            steer_angle=self.actuator_state.steer_angle,
            prev_pos=None,
            params=self.params,
        )
        _sync_nav_state(state, idx)


__all__ = [
    "DEFAULT_TRACKED_UGV_PARAMS",
    "DEFAULT_WHEELED_UGV_PARAMS",
    "TrackedUgvPlatform",
    "UgvActuatorState",
    "UgvParams",
    "WheeledUgvPlatform",
    "step_ugv",
]
