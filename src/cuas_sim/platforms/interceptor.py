"""AIR_INTERCEPTOR boost/sustain/drag and autopilot-lag platform model (SPEC §4.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.core.coords import G0, wrap_pi
from cuas_sim.core.registries import register_platform
from cuas_sim.core.state import MAX_SLOTS, AltMode, PlatformType, WorldState

if TYPE_CHECKING:
    from cuas_sim.command.schemas import InterceptorConfig


@dataclass(frozen=True)
class InterceptorParams:
    """Notional boost/sustain/coast aerodynamic and autopilot parameters."""

    boost_accel_mps2: float = 60.0  # notional
    boost_time_s: float = 1.8  # notional
    sustain_accel_mps2: float = 15.0  # notional
    sustain_time_s: float = 6.0  # notional
    drag_coeff: float = 0.0005  # notional (rho * S * Cd) / (2 * m) [1/m]
    max_g: float = 20.0  # notional structural normal acceleration limit [g]
    k_lift: float = 0.12  # notional aero normal-accel coeff: a_max = min(G_max*g, k_L*v^2) [1/m]
    tau_ap_s: float = 0.12  # notional first-order lateral acceleration autopilot lag [s]
    propulsion_energy_fraction: float = 0.85  # notional share of energy used by motor impulse
    coast_battery_burn_per_s: float = 0.005  # notional avionics drain during coast [1/s]

    @classmethod
    def from_config(cls, cfg: InterceptorConfig) -> InterceptorParams:
        """Build InterceptorParams from a validated Pydantic InterceptorConfig."""
        return cls(
            boost_accel_mps2=float(cfg.boost_accel_mps2),
            boost_time_s=float(cfg.boost_time_s),
            sustain_accel_mps2=float(cfg.sustain_accel_mps2),
            sustain_time_s=float(cfg.sustain_time_s),
            drag_coeff=float(cfg.drag_coeff),
            max_g=float(cfg.max_g),
            tau_ap_s=float(cfg.tau_ap_s),
        )


DEFAULT_INTERCEPTOR_PARAMS = InterceptorParams()


@dataclass
class InterceptorActuatorState:
    """Per-slot internal autopilot lag state reset on each episode."""

    lat_accel: NDArray[np.float64]

    @classmethod
    def create(cls, n_slots: int = MAX_SLOTS) -> InterceptorActuatorState:
        return cls(lat_accel=np.zeros((n_slots, 3), dtype=np.float64))

    def reset(self) -> None:
        self.lat_accel.fill(0.0)


def _eval_terrain(
    terrain: Any,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Query terrain elevation for 1D arrays (x, y) across provider/callable interfaces."""
    if terrain is None:
        return np.zeros_like(x, dtype=np.float64)
    if callable(terrain):
        return np.asarray(terrain(x, y), dtype=np.float64)
    if hasattr(terrain, "elevation_array"):
        return np.asarray(terrain.elevation_array(x, y), dtype=np.float64)
    if hasattr(terrain, "elevation"):
        try:
            vals = np.asarray(terrain.elevation(x, y), dtype=np.float64)
            if vals.shape == x.shape:
                return vals
        except (TypeError, ValueError):
            pass
        return np.array(
            [float(terrain.elevation(float(xi), float(yi))) for xi, yi in zip(x, y, strict=True)],
            dtype=np.float64,
        )
    raise TypeError(f"Unsupported terrain object: {type(terrain)!r}")


def step_interceptor_ideal_kernel(
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    lat_accel: NDArray[np.float64],
    accel_cmd: NDArray[np.float64],
    speed: float | NDArray[np.float64],
    tau_ap: float,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Clean constant-speed 3D homing kernel (no gravity/drag) with single-lag autopilot.

    Matches Zarchan single-time-constant autopilot lag dynamics:
        d(lat_accel)/dt = (accel_cmd - lat_accel) / tau_ap
    integrated via exact zero-order-hold exponential alpha = 1 - exp(-dt / tau_ap),
    rotating velocity at exact constant speed. Supports both (3,) and (N, 3) inputs.
    """
    pos_arr = np.asarray(pos, dtype=np.float64)
    single = pos_arr.ndim == 1
    if single:
        pos_b = pos_arr[None, :]
        vel_b = np.asarray(vel, dtype=np.float64)[None, :]
        lat_b = np.asarray(lat_accel, dtype=np.float64)[None, :]
        cmd_b = np.asarray(accel_cmd, dtype=np.float64)[None, :]
        spd_b = np.broadcast_to(np.asarray(speed, dtype=np.float64), (1,))[:, None]
    else:
        pos_b = pos_arr
        vel_b = np.asarray(vel, dtype=np.float64)
        lat_b = np.asarray(lat_accel, dtype=np.float64)
        cmd_b = np.asarray(accel_cmd, dtype=np.float64)
        spd_b = np.broadcast_to(np.asarray(speed, dtype=np.float64), (pos_b.shape[0],))[:, None]

    alpha = 1.0 - math.exp(-dt / tau_ap) if tau_ap > 0.0 else 1.0
    lat_new = lat_b + alpha * (cmd_b - lat_b)

    v_norm = np.maximum(np.linalg.norm(vel_b, axis=-1, keepdims=True), 1e-12)
    v_hat = vel_b / v_norm
    v_cur = v_hat * spd_b

    a_perp = lat_new - np.sum(lat_new * v_hat, axis=-1, keepdims=True) * v_hat
    a_mag = np.linalg.norm(a_perp, axis=-1, keepdims=True)
    safe_spd = np.maximum(spd_b, 1e-12)
    dtheta = (a_mag * dt) / safe_spd

    a_hat = np.where(a_mag > 1e-12, a_perp / np.maximum(a_mag, 1e-12), 0.0)
    vel_new = v_cur * np.cos(dtheta) + a_hat * spd_b * np.sin(dtheta)
    pos_new = pos_b + 0.5 * (v_cur + vel_new) * dt

    if single:
        return pos_new[0], vel_new[0], lat_new[0]
    return pos_new, vel_new, lat_new


def interceptor_kinematics_step(
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    rpy: NDArray[np.float64],
    speed: NDArray[np.float64],
    load_factor_g: NDArray[np.float64],
    energy: NDArray[np.float32],
    burn_time_s: NDArray[np.float32],
    terrain_contact: NDArray[np.bool_],
    lat_accel_state: NDArray[np.float64],
    accel_cmd: NDArray[np.float64],
    idx: NDArray[np.intp],
    dt: float,
    terrain: Any = None,
    wind: NDArray[np.float64] | None = None,
    prev_pos: NDArray[np.float64] | None = None,
    params: InterceptorParams | None = None,
    gravity_enabled: bool = True,
    drag_enabled: bool = True,
) -> None:
    """Vectorized 3D boost/sustain/coast interceptor kernel on (64, ...) arrays."""
    if idx.size == 0:
        return

    p = DEFAULT_INTERCEPTOR_PARAMS if params is None else params
    if prev_pos is not None:
        prev_pos[idx] = pos[idx]

    vel_cur = vel[idx]
    v_air_vec = vel_cur - wind[idx] if wind is not None else vel_cur
    v_air = np.linalg.norm(v_air_vec, axis=-1)

    # Unit direction: airspeed vector when moving, else body forward vector from rpy
    theta_cur = rpy[idx, 1]
    psi_cur = rpy[idx, 2]
    fwd_body = np.stack(
        [
            np.cos(theta_cur) * np.cos(psi_cur),
            np.cos(theta_cur) * np.sin(psi_cur),
            np.sin(theta_cur),
        ],
        axis=-1,
    )
    moving = v_air > 1e-3
    v_hat = np.where(
        moving[:, None],
        v_air_vec / np.maximum(v_air, 1e-12)[:, None],
        fwd_body,
    )

    # 1. Propulsion phase (boost -> sustain -> coast) & finite impulse energy burn
    t_burn_cur = burn_time_s[idx].astype(np.float64)
    t_burn_next = t_burn_cur + dt
    e_cur = energy[idx].astype(np.float64)
    has_energy = e_cur > 0.0

    in_boost = t_burn_cur < p.boost_time_s
    in_sustain = (~in_boost) & (t_burn_cur < (p.boost_time_s + p.sustain_time_s))
    axial_thrust = np.where(
        has_energy,
        np.where(in_boost, p.boost_accel_mps2, np.where(in_sustain, p.sustain_accel_mps2, 0.0)),
        0.0,
    )

    total_impulse = (
        p.boost_accel_mps2 * p.boost_time_s + p.sustain_accel_mps2 * p.sustain_time_s
    )
    if total_impulse > 0.0:
        prop_burn = (axial_thrust * dt / total_impulse) * p.propulsion_energy_fraction
    else:
        prop_burn = np.zeros_like(axial_thrust)
    e_new = np.maximum(
        0.0,
        e_cur - np.where(has_energy, prop_burn + p.coast_battery_burn_per_s * dt, 0.0),
    )

    # 2. Aerodynamic drag deceleration
    a_drag = p.drag_coeff * (v_air * v_air) if drag_enabled else np.zeros_like(v_air)

    # 3. Normal acceleration limit a_max(v) = min(G_max * g, k_L * v^2) + gravity comp + lag
    a_max = np.minimum(p.max_g * G0, p.k_lift * (v_air * v_air))

    cmd_raw = accel_cmd[idx]
    cmd_perp = cmd_raw - np.sum(cmd_raw * v_hat, axis=-1, keepdims=True) * v_hat

    if gravity_enabled:
        grav_vec = np.array([0.0, 0.0, -G0], dtype=np.float64)
        grav_perp = grav_vec - np.sum(grav_vec * v_hat, axis=-1, keepdims=True) * v_hat
        aero_cmd = np.where(has_energy[:, None], cmd_perp - grav_perp, 0.0)
    else:
        aero_cmd = np.where(has_energy[:, None], cmd_perp, 0.0)

    # Saturate commanded normal acceleration to airspeed-dependent authority
    cmd_norm = np.linalg.norm(aero_cmd, axis=-1, keepdims=True)
    scale_cmd = np.where(
        cmd_norm > a_max[:, None],
        a_max[:, None] / np.maximum(cmd_norm, 1e-12),
        1.0,
    )
    aero_cmd = aero_cmd * scale_cmd

    alpha_ap = 1.0 - math.exp(-dt / p.tau_ap_s) if p.tau_ap_s > 0.0 else 1.0
    lat_cur = lat_accel_state[idx]
    lat_new = lat_cur + alpha_ap * (aero_cmd - lat_cur)
    lat_accel_state[idx] = lat_new

    a_aero_perp = lat_new - np.sum(lat_new * v_hat, axis=-1, keepdims=True) * v_hat
    aero_norm = np.linalg.norm(a_aero_perp, axis=-1, keepdims=True)
    scale_act = np.where(
        aero_norm > a_max[:, None],
        a_max[:, None] / np.maximum(aero_norm, 1e-12),
        1.0,
    )
    a_aero_perp = a_aero_perp * scale_act

    # 4. Total acceleration & integration
    a_total = (axial_thrust - a_drag)[:, None] * v_hat + a_aero_perp
    if gravity_enabled:
        a_total[:, 2] -= G0

    vel_new = vel_cur + a_total * dt
    pos_new = pos[idx] + 0.5 * (vel_cur + vel_new) * dt

    v_air_new = vel_new - wind[idx] if wind is not None else vel_new
    speed_new = np.linalg.norm(v_air_new, axis=-1)

    # Align body attitude (+X_body) with velocity vector when moving
    horiz = np.hypot(vel_new[:, 0], vel_new[:, 1])
    moving_new = speed_new > 1e-3
    psi_new = np.where(horiz > 1e-3, np.arctan2(vel_new[:, 1], vel_new[:, 0]), psi_cur)
    theta_new = np.where(moving_new, np.arctan2(vel_new[:, 2], horiz), theta_cur)

    pos[idx] = pos_new
    vel[idx] = vel_new
    rpy[idx, 0] = 0.0
    rpy[idx, 1] = theta_new
    rpy[idx, 2] = psi_new
    speed[idx] = speed_new
    load_factor_g[idx] = np.linalg.norm(a_aero_perp, axis=-1) / G0
    energy[idx] = e_new.astype(np.float32)
    burn_time_s[idx] = t_burn_next.astype(np.float32)

    terr_after = _eval_terrain(terrain, pos_new[:, 0], pos_new[:, 1])
    terrain_contact[idx] |= pos_new[:, 2] <= terr_after


def _intent_to_accel_cmd(
    state: WorldState,
    intent: Any,
    idx: NDArray[np.intp],
    terrain: Any,
) -> NDArray[np.float64]:
    """Fallback 3D acceleration command derived from platform-agnostic IntentBuffers."""
    cmd = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
    v = np.maximum(state.speed[idx], 20.0)
    psi = state.rpy[idx, 2]
    psi_err = wrap_pi(intent.heading_rad[idx] - psi)
    a_lat = np.clip(2.5 * v * psi_err, -150.0, 150.0)

    # Lateral unit vector perpendicular to heading in horizontal plane (left of track)
    lat_x = -np.sin(psi)
    lat_y = np.cos(psi)

    z_target = intent.alt_m[idx].copy()
    is_agl = intent.alt_mode[idx] == int(AltMode.AGL)
    if np.any(is_agl):
        terr = _eval_terrain(terrain, state.pos[idx, 0], state.pos[idx, 1])
        z_target = np.where(is_agl, terr + z_target, z_target)

    z_err = z_target - state.pos[idx, 2]
    vz_cmd = np.clip(1.5 * z_err, -0.7 * v, 0.7 * v)
    a_z = np.clip(3.0 * (vz_cmd - state.vel[idx, 2]), -100.0, 100.0)

    cmd[idx, 0] = a_lat * lat_x
    cmd[idx, 1] = a_lat * lat_y
    cmd[idx, 2] = a_z
    return cmd


@register_platform(PlatformType.AIR_INTERCEPTOR)
@dataclass
class InterceptorPlatform:
    """Registered AIR_INTERCEPTOR mobility model wrapping `interceptor_kinematics_step`."""

    params: InterceptorParams = field(default_factory=InterceptorParams)
    actuator_state: InterceptorActuatorState = field(
        default_factory=InterceptorActuatorState.create
    )

    def reset(self) -> None:
        """Reset per-slot internal lateral autopilot state for a new episode."""
        self.actuator_state.reset()

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
        accel_cmd: NDArray[np.float64] | None = None,
        params: InterceptorParams | None = None,
    ) -> None:
        """Advance all active AIR_INTERCEPTOR slots in `idx` by `dt` seconds."""
        if idx.size == 0:
            return
        state.prev_pos[idx] = state.pos[idx]
        cmd = (
            _intent_to_accel_cmd(state, intent, idx, terrain)
            if accel_cmd is None
            else accel_cmd
        )
        interceptor_kinematics_step(
            pos=state.pos,
            vel=state.vel,
            rpy=state.rpy,
            speed=state.speed,
            load_factor_g=state.load_factor_g,
            energy=state.energy,
            burn_time_s=state.burn_time_s,
            terrain_contact=state.terrain_contact,
            lat_accel_state=self.actuator_state.lat_accel,
            accel_cmd=cmd,
            idx=idx,
            dt=dt,
            terrain=terrain,
            wind=wind,
            prev_pos=None,
            params=self.params if params is None else params,
        )
        delta_pos = state.pos[idx] - state.prev_pos[idx]
        jammed = state.gnss_jammed[idx]
        state.nav_pos[idx] = np.where(
            jammed[:, None],
            state.nav_pos[idx] + delta_pos,
            state.pos[idx],
        )
        state.nav_vel[idx] = state.vel[idx]

