"""AIR_QUADCOPTER anisotropic 3-DOF multirotor platform model (SPEC §4.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.core.coords import G0, wrap_pi
from cuas_sim.core.registries import register_platform
from cuas_sim.core.state import MAX_SLOTS, AltMode, PlatformType, WorldState
from cuas_sim.terrain.provider import GridTerrain

_PI: float = math.pi
_TWO_PI: float = 2.0 * math.pi
_AGL_LOOKAHEAD_SHORT_S: tuple[float, ...] = (0.15, 0.4)


@dataclass(frozen=True)
class QuadcopterParams:
    """Notional anisotropic 3-DOF multirotor parameters for Group 1/2 quadcopters."""

    mass_kg: float = 4.5  # notional
    thrust_to_weight_max: float = 2.2  # notional max T/W ratio
    tilt_max_rad: float = math.radians(38.0)  # notional max tilt angle [rad]
    tau_att_s: float = 0.18  # notional first-order tilt-attitude lag [s]
    yaw_rate_max_rad_s: float = math.radians(180.0)  # notional max yaw rate [rad/s]
    v_max_mps: float = 28.0  # notional max commanded horizontal airspeed [m/s]
    v_climb_max_mps: float = 12.0  # notional max climb speed [m/s]
    v_descent_max_mps: float = 5.0  # notional vortex-ring sink rate limit [m/s]
    a_down_max_mps2: float = 0.9 * G0  # notional max downward acceleration [m/s^2]
    kd_xy: float = 0.035  # notional quadratic horizontal drag coeff [N/(m/s)^2]
    kd_z: float = 0.055  # notional quadratic vertical drag coeff [N/(m/s)^2]
    k_vel_xy: float = 2.5  # notional horizontal velocity tracking gain [1/s]
    k_alt: float = 1.2  # notional altitude error to climb-rate gain [1/s]
    k_vz: float = 3.5  # notional vertical velocity tracking gain [1/s]
    k_yaw: float = 4.0  # notional yaw proportional gain [1/s]
    lookahead_times_s: tuple[float, ...] = (1.0, 2.5, 5.0)  # notional AGL lookahead horizons [s]
    avionics_energy_rate_per_s: float = 0.0004  # notional baseline avionics draw [1/s]
    hover_energy_rate_per_s: float = 0.0036  # notional hover-thrust draw (P ~ T^(3/2)) [1/s]
    default_micro_doppler_rcs: float = 0.008  # notional rotor micro-Doppler RCS floor [m^2]


DEFAULT_QUADCOPTER_PARAMS = QuadcopterParams()


@dataclass
class QuadcopterActuatorState:
    """Per-slot internal attitude state for quadcopter tilt-attitude lag."""

    tilt_accel_xy: NDArray[np.float64]
    initialized: NDArray[np.bool_]

    @classmethod
    def create(cls, n_slots: int = MAX_SLOTS) -> QuadcopterActuatorState:
        return cls(
            tilt_accel_xy=np.zeros((n_slots, 2), dtype=np.float64),
            initialized=np.zeros(n_slots, dtype=np.bool_),
        )

    def reset(self) -> None:
        self.tilt_accel_xy.fill(0.0)
        self.initialized.fill(False)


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


def step_quadcopter(
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    rpy: NDArray[np.float64],
    speed: NDArray[np.float64],
    load_factor_g: NDArray[np.float64],
    energy: NDArray[np.float32],
    terrain_contact: NDArray[np.bool_],
    intent_heading_rad: NDArray[np.float64],
    intent_alt_m: NDArray[np.float64],
    intent_alt_mode: NDArray[np.int8],
    intent_speed_mps: NDArray[np.float64],
    tilt_accel_xy: NDArray[np.float64],
    attitude_initialized: NDArray[np.bool_],
    idx: NDArray[np.intp],
    dt: float,
    terrain: Any = None,
    wind: NDArray[np.float64] | None = None,
    prev_pos: NDArray[np.float64] | None = None,
    micro_doppler_rcs: NDArray[np.float32] | None = None,
    params: QuadcopterParams | None = None,
) -> None:
    """Vectorized anisotropic 3-DOF multirotor kernel on (64, ...) arrays.

    Coordinate convention (`core/coords.py`):
        ENU (+X East, +Y North, +Z Up), yaw psi=0 -> +East CCW toward +North.
        R_body->ENU = Rz(psi) @ Ry(-theta) @ Rx(phi), so +Z_body thrust tilts into
        forward motion via nose-down pitch (theta < 0) and left motion via left bank (phi < 0).
    """
    if idx.size == 0 or dt <= 0.0:
        return

    p = DEFAULT_QUADCOPTER_PARAMS if params is None else params
    if idx.size <= 16 and (terrain is None or isinstance(terrain, GridTerrain)):
        _step_quadcopter_scalar(
            pos=pos,
            vel=vel,
            rpy=rpy,
            speed=speed,
            load_factor_g=load_factor_g,
            energy=energy,
            terrain_contact=terrain_contact,
            intent_heading_rad=intent_heading_rad,
            intent_alt_m=intent_alt_m,
            intent_alt_mode=intent_alt_mode,
            intent_speed_mps=intent_speed_mps,
            tilt_accel_xy=tilt_accel_xy,
            attitude_initialized=attitude_initialized,
            slots=idx.tolist(),
            dt=dt,
            terrain=terrain,
            wind=wind,
            prev_pos=prev_pos,
            micro_doppler_rcs=micro_doppler_rcs,
            p=p,
        )
        return

    if prev_pos is not None:
        prev_pos[idx] = pos[idx]

    a_xy_max = G0 * math.tan(p.tilt_max_rad)
    a_up_max = max(0.0, (p.thrust_to_weight_max - 1.0) * G0)
    a_down_max = min(max(0.0, p.a_down_max_mps2), 0.99 * G0)
    a_total_max = max(G0, p.thrust_to_weight_max * G0)
    alpha_att = 1.0 - math.exp(-dt / p.tau_att_s) if p.tau_att_s > 0.0 else 1.0
    inv_mass = 1.0 / p.mass_kg
    kd_xy_m = p.kd_xy * inv_mass
    kd_z_m = p.kd_z * inv_mass
    max_dyaw = p.yaw_rate_max_rad_s * dt

    # Initialize horizontal tilt thrust state from initial rpy on first active tick
    uninit = ~attitude_initialized[idx]
    if np.any(uninit):
        u_idx = idx[uninit]
        phi_u = rpy[u_idx, 0]
        th_u = rpy[u_idx, 1]
        psi_u = rpy[u_idx, 2]
        cphi_u, sphi_u = np.cos(phi_u), np.sin(phi_u)
        cth_u, sth_u = np.cos(th_u), np.sin(th_u)
        cpsi_u, spsi_u = np.cos(psi_u), np.sin(psi_u)
        ux_u = -cpsi_u * sth_u * cphi_u + spsi_u * sphi_u
        uy_u = -spsi_u * sth_u * cphi_u - cpsi_u * sphi_u
        uz_u = np.maximum(cth_u * cphi_u, 0.1)
        tx_u = G0 * ux_u / uz_u
        ty_u = G0 * uy_u / uz_u
        t_norm_u = np.hypot(tx_u, ty_u)
        scale_u = np.where(t_norm_u > a_xy_max, a_xy_max / np.maximum(t_norm_u, 1e-12), 1.0)
        tilt_accel_xy[u_idx, 0] = tx_u * scale_u
        tilt_accel_xy[u_idx, 1] = ty_u * scale_u
        attitude_initialized[u_idx] = True

    pos_cur = pos[idx]
    vel_cur = vel[idx]
    phi = rpy[idx, 0]
    theta = rpy[idx, 1]
    psi = rpy[idx, 2]
    e = energy[idx].astype(np.float64)
    has_energy = e > 0.0

    # 1. Airmass-relative velocity and quadratic aerodynamic drag
    v_air = vel_cur - wind[idx] if wind is not None else vel_cur
    vh_air = np.hypot(v_air[:, 0], v_air[:, 1])
    a_drag_x = -kd_xy_m * vh_air * v_air[:, 0]
    a_drag_y = -kd_xy_m * vh_air * v_air[:, 1]
    a_drag_z = -kd_z_m * np.abs(v_air[:, 2]) * v_air[:, 2]

    # 2. Yaw tracking
    psi_cmd = wrap_pi(intent_heading_rad[idx])
    psi_err = wrap_pi(psi_cmd - psi)
    dyaw = np.clip(p.k_yaw * psi_err * dt, -max_dyaw, max_dyaw)
    psi_new = wrap_pi(psi + dyaw)

    # 3. Vertical guidance + AGL slope-aware lookahead & horizontal speed moderation
    x_now = pos_cur[:, 0]
    y_now = pos_cur[:, 1]
    z_now = pos_cur[:, 2]
    alt_cmd = intent_alt_m[idx]
    is_agl = intent_alt_mode[idx] == int(AltMode.AGL)
    cpsi_cmd = np.cos(psi_cmd)
    spsi_cmd = np.sin(psi_cmd)
    v_des_raw = np.clip(intent_speed_mps[idx], 0.0, p.v_max_mps)
    vax_des = v_des_raw * cpsi_cmd
    vay_des = v_des_raw * spsi_cmd

    v_z_cmd = p.k_alt * (alt_cmd - z_now)
    if terrain is not None and np.any(is_agl):
        terr_now = _eval_terrain(terrain, x_now, y_now)
        agl_now = z_now - terr_now
        wx = wind[idx, 0] if wind is not None else np.zeros_like(z_now)
        wy = wind[idx, 1] if wind is not None else np.zeros_like(z_now)
        vg_raw_x = vax_des + wx
        vg_raw_y = vay_des + wy
        vg_raw_norm = np.hypot(vg_raw_x, vg_raw_y)
        v_horiz = np.hypot(vel_cur[:, 0], vel_cur[:, 1])
        v_ref = np.maximum(v_horiz, vg_raw_norm)
        has_vg = vg_raw_norm > 1e-6
        has_cmd_dir = is_agl & (has_vg | (v_des_raw > 0.1))
        has_vel_dir = is_agl & (v_horiz > 0.25)
        dvx = np.where(has_vel_dir, vel_cur[:, 0] / np.maximum(v_horiz, 1e-12), 0.0)
        dvy = np.where(has_vel_dir, vel_cur[:, 1] / np.maximum(v_horiz, 1e-12), 0.0)
        dir_vg_x = np.where(has_vg, vg_raw_x / np.maximum(vg_raw_norm, 1e-12), cpsi_cmd)
        dir_vg_y = np.where(has_vg, vg_raw_y / np.maximum(vg_raw_norm, 1e-12), spsi_cmd)
        dir1_x = np.where(has_cmd_dir, dir_vg_x, dvx)
        dir1_y = np.where(has_cmd_dir, dir_vg_y, dvy)
        has_dir1 = has_cmd_dir | has_vel_dir
        has_dir2 = has_cmd_dir & has_vel_dir & ((dvx * dir1_x + dvy * dir1_y) < 0.96)

        agl_horizons = (*_AGL_LOOKAHEAD_SHORT_S, *p.lookahead_times_s)
        slope_max = np.zeros_like(z_now)
        samples_d1: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]] = []
        samples_d2: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]] = []
        any_d1 = bool(np.any(has_dir1))
        any_d2 = bool(np.any(has_dir2))
        if any_d1:
            for t_look in agl_horizons:
                d_look = v_ref * t_look
                valid1 = has_dir1 & (d_look > 0.25)
                if np.any(valid1):
                    ta1 = _eval_terrain(
                        terrain,
                        x_now + d_look * dir1_x,
                        y_now + d_look * dir1_y,
                    )
                    samples_d1.append((d_look, ta1, valid1))
                    s1 = np.maximum((ta1 - terr_now) / np.maximum(d_look, 1e-6), 0.0)
                    slope_max = np.where(valid1, np.maximum(slope_max, s1), slope_max)
                if any_d2:
                    valid2 = has_dir2 & (d_look > 0.25)
                    if np.any(valid2):
                        ta2 = _eval_terrain(
                            terrain,
                            x_now + d_look * dvx,
                            y_now + d_look * dvy,
                        )
                        samples_d2.append((d_look, ta2, valid2))
                        s2 = np.maximum((ta2 - terr_now) / np.maximum(d_look, 1e-6), 0.0)
                        slope_max = np.where(valid2, np.maximum(slope_max, s2), slope_max)

        steep_slope = is_agl & (slope_max > 1e-4) & (vg_raw_norm > 0.0)
        s_cap = np.ones_like(z_now)
        vax_agl = vax_des
        vay_agl = vay_des
        braking = np.zeros_like(is_agl)
        if np.any(steep_slope):
            deficit = np.maximum(alt_cmd - agl_now, 0.0)
            v_climb_avail = np.maximum(
                0.1 * p.v_climb_max_mps,
                0.85 * p.v_climb_max_mps - p.k_alt * deficit,
            )
            v_floor = np.where(v_des_raw > 0.0, np.minimum(v_des_raw, 0.05 * p.v_max_mps), 0.0)
            v_cap = np.maximum(v_climb_avail / np.maximum(slope_max, 1e-6), v_floor)
            s_cap = np.where(
                steep_slope,
                np.minimum(1.0, v_cap / np.maximum(vg_raw_norm, 1e-12)),
                1.0,
            )
            braking = steep_slope & (s_cap < 1.0)
            vax_cap = s_cap * vg_raw_x - wx
            vay_cap = s_cap * vg_raw_y - wy
            va_norm = np.hypot(vax_cap, vay_cap)
            va_scale = np.where(
                va_norm > p.v_max_mps,
                p.v_max_mps / np.maximum(va_norm, 1e-12),
                1.0,
            )
            vax_agl = np.where(braking, vax_cap * va_scale, vax_des)
            vay_agl = np.where(braking, vay_cap * va_scale, vay_des)

        v_gnd_cmd = np.where(
            (v_des_raw > 0.0) | braking,
            np.hypot(vax_agl + wx, vay_agl + wy),
            0.0,
        )
        v_eff = np.maximum(np.maximum(v_horiz, v_gnd_cmd), 1.0)
        inv_k_alt = 1.0 / max(p.k_alt, 1e-6)
        v_z_agl = p.k_alt * (alt_cmd - agl_now)
        for d_look, ta, valid in samples_d1:
            t_reach = d_look / v_eff
            t_alt = np.maximum(t_reach, inv_k_alt)
            v_z_req = (ta - terr_now) / np.maximum(t_reach, 1e-6) + (alt_cmd - agl_now) / t_alt
            v_z_agl = np.where(valid, np.maximum(v_z_agl, v_z_req), v_z_agl)
        for d_look, ta, valid in samples_d2:
            t_reach = d_look / v_eff
            t_alt = np.maximum(t_reach, inv_k_alt)
            v_z_req = (ta - terr_now) / np.maximum(t_reach, 1e-6) + (alt_cmd - agl_now) / t_alt
            v_z_agl = np.where(valid, np.maximum(v_z_agl, v_z_req), v_z_agl)

        emerg_low = (
            steep_slope
            & (alt_cmd > 1e-3)
            & (agl_now < 0.5 * alt_cmd)
            & (v_z_agl > 0.8 * p.v_climb_max_mps)
        )
        if np.any(emerg_low):
            v_emerg = np.where(v_des_raw > 0.0, np.minimum(v_des_raw, 0.05 * p.v_max_mps), 0.0)
            s_emerg = np.minimum(s_cap, v_emerg / np.maximum(vg_raw_norm, 1e-12))
            em_brake = emerg_low & (s_emerg < 1.0)
            vax_em = s_emerg * vg_raw_x - wx
            vay_em = s_emerg * vg_raw_y - wy
            em_norm = np.hypot(vax_em, vay_em)
            em_scale = np.where(
                em_norm > p.v_max_mps,
                p.v_max_mps / np.maximum(em_norm, 1e-12),
                1.0,
            )
            vax_agl = np.where(em_brake, vax_em * em_scale, vax_agl)
            vay_agl = np.where(em_brake, vay_em * em_scale, vay_agl)

        vax_des = np.where(is_agl, vax_agl, vax_des)
        vay_des = np.where(is_agl, vay_agl, vay_des)
        v_z_cmd = np.where(is_agl, v_z_agl, v_z_cmd)

    # 4. Tilt-limited horizontal thrust + first-order attitude lag (tau_att)
    a_cmd_x = p.k_vel_xy * (vax_des - v_air[:, 0]) - a_drag_x
    a_cmd_y = p.k_vel_xy * (vay_des - v_air[:, 1]) - a_drag_y
    a_cmd_norm = np.hypot(a_cmd_x, a_cmd_y)
    scale_cmd = np.where(a_cmd_norm > a_xy_max, a_xy_max / np.maximum(a_cmd_norm, 1e-12), 1.0)
    a_cmd_x = a_cmd_x * scale_cmd
    a_cmd_y = a_cmd_y * scale_cmd

    tx_cur = tilt_accel_xy[idx, 0]
    ty_cur = tilt_accel_xy[idx, 1]
    tx_new = np.where(has_energy, tx_cur + alpha_att * (a_cmd_x - tx_cur), 0.0)
    ty_new = np.where(has_energy, ty_cur + alpha_att * (a_cmd_y - ty_cur), 0.0)
    t_xy_norm = np.hypot(tx_new, ty_new)
    scale_xy = np.where(t_xy_norm > a_xy_max, a_xy_max / np.maximum(t_xy_norm, 1e-12), 1.0)
    tx_new = tx_new * scale_xy
    ty_new = ty_new * scale_xy

    # Vertical acceleration bounds (T/W climb limit, bounded descent / vortex-ring limit)
    v_z_cmd = np.clip(v_z_cmd, -p.v_descent_max_mps, p.v_climb_max_mps)
    a_z_net_cmd = np.clip(p.k_vz * (v_z_cmd - vel_cur[:, 2]) - a_drag_z, -a_down_max, a_up_max)
    tz_new = np.where(has_energy, G0 + a_z_net_cmd, 0.0)

    # Enforce total thrust magnitude T/W_max * g
    t_spec = np.sqrt(tx_new * tx_new + ty_new * ty_new + tz_new * tz_new)
    scale_tot = np.where(t_spec > a_total_max, a_total_max / np.maximum(t_spec, 1e-12), 1.0)
    tx_new = tx_new * scale_tot
    ty_new = ty_new * scale_tot
    tz_new = tz_new * scale_tot
    t_spec = t_spec * scale_tot

    tilt_accel_xy[idx, 0] = tx_new
    tilt_accel_xy[idx, 1] = ty_new

    # 5. Hover-dominant induced power draw: P ~ T^(3/2)
    t_ratio = t_spec / G0
    burn = (p.avionics_energy_rate_per_s + p.hover_energy_rate_per_s * (t_ratio**1.5)) * dt
    e_new = np.where(has_energy, np.maximum(0.0, e - burn), 0.0)

    # 6. Attitude (phi, theta) aligned with thrust vector in body FLU frame
    safe_t = np.maximum(t_spec, 1e-9)
    ux = np.where(has_energy, tx_new / safe_t, 0.0)
    uy = np.where(has_energy, ty_new / safe_t, 0.0)
    uz = np.where(has_energy, tz_new / safe_t, 1.0)
    cpsi_n = np.cos(psi_new)
    spsi_n = np.sin(psi_new)
    u_fwd = ux * cpsi_n + uy * spsi_n
    u_left = -ux * spsi_n + uy * cpsi_n

    theta_powered = np.arctan2(-u_fwd, uz)
    phi_powered = np.arctan2(-u_left, np.hypot(u_fwd, uz))
    phi_new = np.where(has_energy, phi_powered, phi + alpha_att * (0.0 - phi))
    theta_new = np.where(has_energy, theta_powered, theta + alpha_att * (0.0 - theta))

    # 7. Integrate velocity and position (trapezoidal)
    ax = tx_new + a_drag_x
    ay = ty_new + a_drag_y
    az = (tz_new - G0) + a_drag_z

    vel_new = np.empty_like(vel_cur)
    vel_new[:, 0] = vel_cur[:, 0] + ax * dt
    vel_new[:, 1] = vel_cur[:, 1] + ay * dt
    vel_new[:, 2] = vel_cur[:, 2] + az * dt

    pos_new = pos_cur + 0.5 * (vel_cur + vel_new) * dt
    v_air_new = vel_new - wind[idx] if wind is not None else vel_new
    speed_new = np.linalg.norm(v_air_new, axis=-1)

    pos[idx] = pos_new
    vel[idx] = vel_new
    rpy[idx, 0] = phi_new
    rpy[idx, 1] = theta_new
    rpy[idx, 2] = psi_new
    speed[idx] = speed_new
    load_factor_g[idx] = np.where(has_energy, t_ratio, 0.0)
    energy[idx] = e_new.astype(np.float32)

    if micro_doppler_rcs is not None:
        md_cur = micro_doppler_rcs[idx]
        md_powered = np.where(md_cur > 0.0, md_cur, np.float32(p.default_micro_doppler_rcs))
        micro_doppler_rcs[idx] = np.where(e_new > 0.0, md_powered, np.float32(0.0))

    terr_after = _eval_terrain(terrain, pos_new[:, 0], pos_new[:, 1])
    terrain_contact[idx] |= pos_new[:, 2] <= terr_after


def _step_quadcopter_scalar(
    *,
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    rpy: NDArray[np.float64],
    speed: NDArray[np.float64],
    load_factor_g: NDArray[np.float64],
    energy: NDArray[np.float32],
    terrain_contact: NDArray[np.bool_],
    intent_heading_rad: NDArray[np.float64],
    intent_alt_m: NDArray[np.float64],
    intent_alt_mode: NDArray[np.int8],
    intent_speed_mps: NDArray[np.float64],
    tilt_accel_xy: NDArray[np.float64],
    attitude_initialized: NDArray[np.bool_],
    slots: list[int],
    dt: float,
    terrain: GridTerrain | None,
    wind: NDArray[np.float64] | None,
    prev_pos: NDArray[np.float64] | None,
    micro_doppler_rcs: NDArray[np.float32] | None,
    p: QuadcopterParams,
) -> None:
    """Fast scalar math kernel for small active quadcopter slot counts."""
    a_xy_max = G0 * math.tan(p.tilt_max_rad)
    a_up_max = (p.thrust_to_weight_max - 1.0) * G0
    if a_up_max < 0.0:
        a_up_max = 0.0
    a_down_max = p.a_down_max_mps2
    if a_down_max < 0.0:
        a_down_max = 0.0
    elif a_down_max > 0.99 * G0:
        a_down_max = 0.99 * G0
    a_total_max = p.thrust_to_weight_max * G0
    if a_total_max < G0:
        a_total_max = G0
    alpha_att = 1.0 - math.exp(-dt / p.tau_att_s) if p.tau_att_s > 0.0 else 1.0
    inv_mass = 1.0 / p.mass_kg
    kd_xy_m = p.kd_xy * inv_mass
    kd_z_m = p.kd_z * inv_mass
    max_dyaw = p.yaw_rate_max_rad_s * dt
    k_vel_xy = p.k_vel_xy
    k_alt = p.k_alt
    k_vz = p.k_vz
    k_yaw = p.k_yaw
    v_max = p.v_max_mps
    v_climb_max = p.v_climb_max_mps
    v_descent_max = p.v_descent_max_mps
    avionics_rate = p.avionics_energy_rate_per_s
    hover_rate = p.hover_energy_rate_per_s
    default_md = p.default_micro_doppler_rcs
    agl_horizons = (*_AGL_LOOKAHEAD_SHORT_S, *p.lookahead_times_s)
    inv_k_alt = 1.0 / (k_alt if k_alt > 1e-6 else 1e-6)
    v_emerg_floor = 0.05 * v_max
    agl_mode = int(AltMode.AGL)
    elev_fn = terrain.elevation if terrain is not None else None
    has_wind = wind is not None
    inv_g0 = 1.0 / G0

    for k in slots:
        x_now = float(pos[k, 0])
        y_now = float(pos[k, 1])
        z_now = float(pos[k, 2])
        if prev_pos is not None:
            prev_pos[k, 0] = x_now
            prev_pos[k, 1] = y_now
            prev_pos[k, 2] = z_now

        vx = float(vel[k, 0])
        vy = float(vel[k, 1])
        vz = float(vel[k, 2])
        phi = float(rpy[k, 0])
        theta = float(rpy[k, 1])
        psi = float(rpy[k, 2])
        e = float(energy[k])

        if not attitude_initialized[k]:
            cphi_u = math.cos(phi)
            sphi_u = math.sin(phi)
            cth_u = math.cos(theta)
            sth_u = math.sin(theta)
            cpsi_u = math.cos(psi)
            spsi_u = math.sin(psi)
            uz_u = cth_u * cphi_u
            if uz_u < 0.1:
                uz_u = 0.1
            ux_u = -cpsi_u * sth_u * cphi_u + spsi_u * sphi_u
            uy_u = -spsi_u * sth_u * cphi_u - cpsi_u * sphi_u
            tx_u = G0 * ux_u / uz_u
            ty_u = G0 * uy_u / uz_u
            tn_u = math.hypot(tx_u, ty_u)
            if tn_u > a_xy_max:
                sc_u = a_xy_max / tn_u
                tx_u *= sc_u
                ty_u *= sc_u
            tilt_accel_xy[k, 0] = tx_u
            tilt_accel_xy[k, 1] = ty_u
            attitude_initialized[k] = True

        if has_wind:
            wx = float(wind[k, 0])
            wy = float(wind[k, 1])
            wz = float(wind[k, 2])
        else:
            wx = 0.0
            wy = 0.0
            wz = 0.0

        vax = vx - wx
        vay = vy - wy
        vaz = vz - wz
        vh_air = math.hypot(vax, vay)

        a_drag_x = -kd_xy_m * vh_air * vax
        a_drag_y = -kd_xy_m * vh_air * vay
        a_drag_z = -kd_z_m * abs(vaz) * vaz

        psi_cmd = (float(intent_heading_rad[k]) + _PI) % _TWO_PI - _PI
        if psi_cmd <= -_PI:
            psi_cmd += _TWO_PI
        psi_err = (psi_cmd - psi + _PI) % _TWO_PI - _PI
        if psi_err <= -_PI:
            psi_err += _TWO_PI
        dyaw = k_yaw * psi_err * dt
        if dyaw > max_dyaw:
            dyaw = max_dyaw
        elif dyaw < -max_dyaw:
            dyaw = -max_dyaw
        psi_new = (psi + dyaw + _PI) % _TWO_PI - _PI
        if psi_new <= -_PI:
            psi_new += _TWO_PI

        if e > 0.0:
            alt_cmd = float(intent_alt_m[k])
            is_agl_k = int(intent_alt_mode[k]) == agl_mode
            cpsi_cmd = math.cos(psi_cmd)
            spsi_cmd = math.sin(psi_cmd)
            v_des_raw = float(intent_speed_mps[k])
            if v_des_raw < 0.0:
                v_des_raw = 0.0
            elif v_des_raw > v_max:
                v_des_raw = v_max
            vax_des = v_des_raw * cpsi_cmd
            vay_des = v_des_raw * spsi_cmd

            if is_agl_k and elev_fn is not None:
                terr_now = elev_fn(x_now, y_now)
                agl_now = z_now - terr_now
                vg_raw_x = vax_des + wx
                vg_raw_y = vay_des + wy
                vg_raw_norm = math.hypot(vg_raw_x, vg_raw_y)
                v_horiz = math.hypot(vx, vy)
                v_ref = v_horiz if v_horiz > vg_raw_norm else vg_raw_norm
                has_vg = vg_raw_norm > 1e-6
                has_cmd_dir = has_vg or (v_des_raw > 0.1)
                has_vel_dir = v_horiz > 0.25
                if has_vel_dir:
                    inv_vh = 1.0 / v_horiz
                    dvx = vx * inv_vh
                    dvy = vy * inv_vh
                else:
                    dvx = 0.0
                    dvy = 0.0
                if has_cmd_dir:
                    if has_vg:
                        inv_vg = 1.0 / (vg_raw_norm if vg_raw_norm > 1e-12 else 1e-12)
                        dir1_x = vg_raw_x * inv_vg
                        dir1_y = vg_raw_y * inv_vg
                    else:
                        dir1_x = cpsi_cmd
                        dir1_y = spsi_cmd
                    has_dir1 = True
                    has_dir2 = has_vel_dir and ((dvx * dir1_x + dvy * dir1_y) < 0.96)
                elif has_vel_dir:
                    dir1_x = dvx
                    dir1_y = dvy
                    has_dir1 = True
                    has_dir2 = False
                else:
                    dir1_x = 0.0
                    dir1_y = 0.0
                    has_dir1 = False
                    has_dir2 = False

                slope_max = 0.0
                terr_samples: list[tuple[float, float]] = []
                if has_dir1:
                    for t_look in agl_horizons:
                        d_look = v_ref * t_look
                        if d_look > 0.25:
                            ta1 = elev_fn(x_now + d_look * dir1_x, y_now + d_look * dir1_y)
                            terr_samples.append((d_look, ta1))
                            s1 = (ta1 - terr_now) / d_look
                            if s1 > slope_max:
                                slope_max = s1
                            if has_dir2:
                                ta2 = elev_fn(x_now + d_look * dvx, y_now + d_look * dvy)
                                terr_samples.append((d_look, ta2))
                                s2 = (ta2 - terr_now) / d_look
                                if s2 > slope_max:
                                    slope_max = s2

                steep_slope = slope_max > 1e-4 and vg_raw_norm > 0.0
                s_cap = 1.0
                braking = False
                if steep_slope:
                    deficit = alt_cmd - agl_now
                    if deficit < 0.0:
                        deficit = 0.0
                    v_climb_avail = 0.85 * v_climb_max - k_alt * deficit
                    min_avail = 0.1 * v_climb_max
                    if v_climb_avail < min_avail:
                        v_climb_avail = min_avail
                    if v_des_raw > 0.0:
                        v_floor = v_des_raw if v_des_raw < v_emerg_floor else v_emerg_floor
                    else:
                        v_floor = 0.0
                    v_cap = v_climb_avail / slope_max
                    if v_cap < v_floor:
                        v_cap = v_floor
                    s_cap_raw = v_cap / (vg_raw_norm if vg_raw_norm > 1e-12 else 1e-12)
                    if s_cap_raw < 1.0:
                        s_cap = s_cap_raw
                        braking = True
                        vax_cap = s_cap * vg_raw_x - wx
                        vay_cap = s_cap * vg_raw_y - wy
                        va_norm = math.hypot(vax_cap, vay_cap)
                        if va_norm > v_max:
                            va_scale = v_max / va_norm
                            vax_cap *= va_scale
                            vay_cap *= va_scale
                        vax_des = vax_cap
                        vay_des = vay_cap

                if v_des_raw > 0.0 or braking:
                    v_gnd_cmd = math.hypot(vax_des + wx, vay_des + wy)
                else:
                    v_gnd_cmd = 0.0
                v_eff = v_horiz if v_horiz > v_gnd_cmd else v_gnd_cmd
                if v_eff < 1.0:
                    v_eff = 1.0

                v_z_cmd = k_alt * (alt_cmd - agl_now)
                for d_look, ta in terr_samples:
                    t_reach = d_look / v_eff
                    t_alt = t_reach if t_reach > inv_k_alt else inv_k_alt
                    v_z_req = (ta - terr_now) / t_reach + (alt_cmd - agl_now) / t_alt
                    if v_z_req > v_z_cmd:
                        v_z_cmd = v_z_req

                if (
                    steep_slope
                    and alt_cmd > 1e-3
                    and agl_now < 0.5 * alt_cmd
                    and v_z_cmd > 0.8 * v_climb_max
                ):
                    if v_des_raw > 0.0:
                        v_emerg = v_des_raw if v_des_raw < v_emerg_floor else v_emerg_floor
                    else:
                        v_emerg = 0.0
                    s_emerg = v_emerg / (vg_raw_norm if vg_raw_norm > 1e-12 else 1e-12)
                    if s_cap < s_emerg:
                        s_emerg = s_cap
                    if s_emerg < 1.0:
                        vax_em = s_emerg * vg_raw_x - wx
                        vay_em = s_emerg * vg_raw_y - wy
                        em_norm = math.hypot(vax_em, vay_em)
                        if em_norm > v_max:
                            em_scale = v_max / em_norm
                            vax_em *= em_scale
                            vay_em *= em_scale
                        vax_des = vax_em
                        vay_des = vay_em
            else:
                v_z_cmd = k_alt * (alt_cmd - z_now)

            a_cmd_x = k_vel_xy * (vax_des - vax) - a_drag_x
            a_cmd_y = k_vel_xy * (vay_des - vay) - a_drag_y
            a_cmd_norm = math.hypot(a_cmd_x, a_cmd_y)
            if a_cmd_norm > a_xy_max:
                sc_c = a_xy_max / a_cmd_norm
                a_cmd_x *= sc_c
                a_cmd_y *= sc_c

            tx_cur = float(tilt_accel_xy[k, 0])
            ty_cur = float(tilt_accel_xy[k, 1])
            tx_new = tx_cur + alpha_att * (a_cmd_x - tx_cur)
            ty_new = ty_cur + alpha_att * (a_cmd_y - ty_cur)
            t_xy_norm = math.hypot(tx_new, ty_new)
            if t_xy_norm > a_xy_max:
                sc_xy = a_xy_max / t_xy_norm
                tx_new *= sc_xy
                ty_new *= sc_xy

            if v_z_cmd < -v_descent_max:
                v_z_cmd = -v_descent_max
            elif v_z_cmd > v_climb_max:
                v_z_cmd = v_climb_max

            a_z_net = k_vz * (v_z_cmd - vz) - a_drag_z
            if a_z_net < -a_down_max:
                a_z_net = -a_down_max
            elif a_z_net > a_up_max:
                a_z_net = a_up_max
            tz_new = G0 + a_z_net

            t_spec = math.sqrt(tx_new * tx_new + ty_new * ty_new + tz_new * tz_new)
            if t_spec > a_total_max:
                sc_tot = a_total_max / t_spec
                tx_new *= sc_tot
                ty_new *= sc_tot
                tz_new *= sc_tot
                t_spec = a_total_max

            tilt_accel_xy[k, 0] = tx_new
            tilt_accel_xy[k, 1] = ty_new

            t_ratio = t_spec * inv_g0
            burn = (avionics_rate + hover_rate * (t_ratio * math.sqrt(t_ratio))) * dt
            e_new = e - burn
            if e_new < 0.0:
                e_new = 0.0

            inv_t = 1.0 / (t_spec if t_spec > 1e-9 else 1e-9)
            ux = tx_new * inv_t
            uy = ty_new * inv_t
            uz = tz_new * inv_t
            cpsi_n = math.cos(psi_new)
            spsi_n = math.sin(psi_new)
            u_fwd = ux * cpsi_n + uy * spsi_n
            u_left = -ux * spsi_n + uy * cpsi_n
            theta_new = math.atan2(-u_fwd, uz)
            phi_new = math.atan2(-u_left, math.hypot(u_fwd, uz))
            load_g = t_ratio
        else:
            tx_new = 0.0
            ty_new = 0.0
            tz_new = 0.0
            tilt_accel_xy[k, 0] = 0.0
            tilt_accel_xy[k, 1] = 0.0
            e_new = 0.0
            phi_new = phi + alpha_att * (0.0 - phi)
            theta_new = theta + alpha_att * (0.0 - theta)
            load_g = 0.0

        ax = tx_new + a_drag_x
        ay = ty_new + a_drag_y
        az = (tz_new - G0) + a_drag_z

        vx_new = vx + ax * dt
        vy_new = vy + ay * dt
        vz_new = vz + az * dt

        x_new = x_now + 0.5 * (vx + vx_new) * dt
        y_new = y_now + 0.5 * (vy + vy_new) * dt
        z_new = z_now + 0.5 * (vz + vz_new) * dt

        dvx = vx_new - wx
        dvy = vy_new - wy
        dvz = vz_new - wz
        speed_new = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)

        pos[k, 0] = x_new
        pos[k, 1] = y_new
        pos[k, 2] = z_new
        vel[k, 0] = vx_new
        vel[k, 1] = vy_new
        vel[k, 2] = vz_new
        rpy[k, 0] = phi_new
        rpy[k, 1] = theta_new
        rpy[k, 2] = psi_new
        speed[k] = speed_new
        load_factor_g[k] = load_g
        energy[k] = e_new

        if micro_doppler_rcs is not None:
            if e_new > 0.0:
                if float(micro_doppler_rcs[k]) <= 0.0:
                    micro_doppler_rcs[k] = default_md
            else:
                micro_doppler_rcs[k] = 0.0

        terr_after = elev_fn(x_new, y_new) if elev_fn is not None else 0.0
        if z_new <= terr_after:
            terrain_contact[k] = True


@register_platform(PlatformType.AIR_QUADCOPTER)
@dataclass
class QuadcopterPlatform:
    """Registered AIR_QUADCOPTER mobility model wrapping `step_quadcopter`."""

    params: QuadcopterParams = field(default_factory=QuadcopterParams)
    actuator_state: QuadcopterActuatorState = field(
        default_factory=QuadcopterActuatorState.create
    )

    def reset(self) -> None:
        """Reset per-slot internal tilt-attitude state for a new episode."""
        self.actuator_state.reset()

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
    ) -> None:
        """Advance all active AIR_QUADCOPTER slots in `idx` by `dt` seconds."""
        if idx.size == 0 or dt <= 0.0:
            return

        if idx.size <= 16 and (terrain is None or isinstance(terrain, GridTerrain)):
            pos = state.pos
            prev_pos = state.prev_pos
            vel = state.vel
            nav_pos = state.nav_pos
            nav_vel = state.nav_vel
            jammed_arr = state.gnss_jammed
            step_quadcopter(
                pos=pos,
                vel=vel,
                rpy=state.rpy,
                speed=state.speed,
                load_factor_g=state.load_factor_g,
                energy=state.energy,
                terrain_contact=state.terrain_contact,
                intent_heading_rad=intent.heading_rad,
                intent_alt_m=intent.alt_m,
                intent_alt_mode=intent.alt_mode,
                intent_speed_mps=intent.speed_mps,
                tilt_accel_xy=self.actuator_state.tilt_accel_xy,
                attitude_initialized=self.actuator_state.initialized,
                idx=idx,
                dt=dt,
                terrain=terrain,
                wind=wind,
                prev_pos=prev_pos,
                micro_doppler_rcs=state.micro_doppler_rcs,
                params=self.params,
            )
            for k in idx.tolist():
                if jammed_arr[k]:
                    nav_pos[k, 0] += pos[k, 0] - prev_pos[k, 0]
                    nav_pos[k, 1] += pos[k, 1] - prev_pos[k, 1]
                    nav_pos[k, 2] += pos[k, 2] - prev_pos[k, 2]
                else:
                    nav_pos[k, 0] = pos[k, 0]
                    nav_pos[k, 1] = pos[k, 1]
                    nav_pos[k, 2] = pos[k, 2]
                nav_vel[k, 0] = vel[k, 0]
                nav_vel[k, 1] = vel[k, 1]
                nav_vel[k, 2] = vel[k, 2]
            return

        state.prev_pos[idx] = state.pos[idx]
        step_quadcopter(
            pos=state.pos,
            vel=state.vel,
            rpy=state.rpy,
            speed=state.speed,
            load_factor_g=state.load_factor_g,
            energy=state.energy,
            terrain_contact=state.terrain_contact,
            intent_heading_rad=intent.heading_rad,
            intent_alt_m=intent.alt_m,
            intent_alt_mode=intent.alt_mode,
            intent_speed_mps=intent.speed_mps,
            tilt_accel_xy=self.actuator_state.tilt_accel_xy,
            attitude_initialized=self.actuator_state.initialized,
            idx=idx,
            dt=dt,
            terrain=terrain,
            wind=wind,
            prev_pos=None,
            micro_doppler_rcs=state.micro_doppler_rcs,
            params=self.params,
        )
        delta_pos = state.pos[idx] - state.prev_pos[idx]
        jammed = state.gnss_jammed[idx]
        state.nav_pos[idx] = np.where(
            jammed[:, None],
            state.nav_pos[idx] + delta_pos,
            state.pos[idx],
        )
        state.nav_vel[idx] = state.vel[idx]
