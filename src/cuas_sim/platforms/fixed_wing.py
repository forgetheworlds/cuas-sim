"""AIR_FIXED_WING 3-DOF energy-maneuverability platform model (SPEC §4.1)."""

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


@dataclass(frozen=True)
class FixedWingParams:
    """Notional 3-DOF Energy-Maneuverability parameters for Group 2/3 fixed-wing UAV."""

    mass_kg: float = 25.0  # notional
    kd0: float = 0.012  # notional: parasitic drag coeff (0.5 * rho * S * Cd0) [N/(m/s)^2]
    kdi: float = 12000.0  # notional: induced drag coeff ((m*g)^2 / (0.5*rho*S*pi*e*AR))
    max_thrust_n: float = 135.0  # notional
    v_min_mps: float = 18.0  # notional
    v_max_mps: float = 85.0  # notional
    phi_max_rad: float = math.radians(75.0)  # notional
    n_max: float = 3.5  # notional max load factor [g]
    roll_rate_max_rad_s: float = math.radians(120.0)  # notional
    psi_dot_max_rad_s: float = 2.0  # notional
    gamma_min_rad: float = math.radians(-45.0)  # notional
    gamma_max_rad: float = math.radians(35.0)  # notional
    tau_gamma_s: float = 0.35  # notional pitch-angle lag
    tau_throttle_s: float = 0.40  # notional throttle lag
    k_psi: float = 2.0  # notional heading proportional gain
    k_alt: float = 0.5  # notional altitude proportional gain
    k_v: float = 1.5  # notional speed tracking gain
    lookahead_times_s: tuple[float, ...] = (1.0, 2.5, 5.0)  # notional AGL lookahead horizons
    energy_burn_idle_per_s: float = 0.001  # notional
    energy_burn_thrust_per_s: float = 0.007  # notional


DEFAULT_FIXED_WING_PARAMS = FixedWingParams()


@dataclass
class FixedWingActuatorState:
    """Per-slot internal actuator state for fixed-wing throttle lag."""

    throttle: NDArray[np.float64]
    initialized: NDArray[np.bool_]

    @classmethod
    def create(cls, n_slots: int = MAX_SLOTS) -> FixedWingActuatorState:
        return cls(
            throttle=np.zeros(n_slots, dtype=np.float64),
            initialized=np.zeros(n_slots, dtype=np.bool_),
        )

    def reset(self) -> None:
        self.throttle.fill(0.0)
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


def step_fixed_wing(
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
    throttle_state: NDArray[np.float64],
    throttle_initialized: NDArray[np.bool_],
    idx: NDArray[np.intp],
    dt: float,
    terrain: Any = None,
    wind: NDArray[np.float64] | None = None,
    prev_pos: NDArray[np.float64] | None = None,
    params: FixedWingParams | None = None,
) -> None:
    """Vectorized 3-DOF Energy-Maneuverability fixed-wing kernel on (64, ...) arrays.

    Coordinate convention (`core/coords.py`):
        ENU (+X East, +Y North, +Z Up), yaw psi=0 -> +East increasing CCW toward +North.
        R_body->ENU = Rz(psi) @ Ry(-theta) @ Rx(phi), where +phi is right-wing-down.
        Coordinated left turn (psi_dot > 0) requires left bank (phi < 0):
            psi_dot = -g * tan(phi) / v
    """
    if idx.size == 0:
        return

    p = DEFAULT_FIXED_WING_PARAMS if params is None else params
    if idx.size <= 16 and (terrain is None or isinstance(terrain, GridTerrain)):
        _step_fixed_wing_scalar(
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
            throttle_state=throttle_state,
            throttle_initialized=throttle_initialized,
            slots=idx.tolist(),
            dt=dt,
            terrain=terrain,
            wind=wind,
            prev_pos=prev_pos,
            p=p,
        )
        return

    if prev_pos is not None:
        prev_pos[idx] = pos[idx]

    phi = rpy[idx, 0]
    gamma = rpy[idx, 1]
    psi = rpy[idx, 2]
    v = np.maximum(speed[idx], 1e-3)
    e = energy[idx].astype(np.float64)

    # Initialize steady-state trim throttle on first active tick per slot
    uninit = ~throttle_initialized[idx]
    if np.any(uninit):
        u_idx = idx[uninit]
        v_u = np.maximum(speed[u_idx], p.v_min_mps)
        n_u = np.clip(1.0 / np.maximum(np.cos(rpy[u_idx, 0]), 0.1), 1.0, p.n_max)
        d0_u = p.kd0 * v_u * v_u
        di_u = p.kdi * (n_u * n_u) / (v_u * v_u)
        t_trim = d0_u + di_u + p.mass_kg * G0 * np.sin(rpy[u_idx, 1])
        throttle_state[u_idx] = np.clip(t_trim / p.max_thrust_n, 0.0, 1.0)
        throttle_initialized[u_idx] = True

    # 1. Heading control -> roll angle command (with right-wing-down +phi convention)
    psi_err = wrap_pi(intent_heading_rad[idx] - psi)
    psi_dot_cmd = np.clip(p.k_psi * psi_err, -p.psi_dot_max_rad_s, p.psi_dot_max_rad_s)

    n_max_safe = max(p.n_max, 1.0)
    phi_lim = min(p.phi_max_rad, math.acos(1.0 / n_max_safe))
    phi_cmd = np.clip(np.arctan(-v * psi_dot_cmd / G0), -phi_lim, phi_lim)

    max_dphi = p.roll_rate_max_rad_s * dt
    phi_new = np.clip(phi + np.clip(phi_cmd - phi, -max_dphi, max_dphi), -phi_lim, phi_lim)

    # Coordinated turn: psi_dot = -g * tan(phi) / v
    v_turn = np.maximum(v, p.v_min_mps)
    psi_dot = -G0 * np.tan(phi_new) / v_turn
    psi_new = wrap_pi(psi + psi_dot * dt)

    # 2. Altitude / Lookahead terrain-following & first-order pitch lag (tau_gamma)
    x_now = pos[idx, 0]
    y_now = pos[idx, 1]
    z_now = pos[idx, 2]
    terr_now = _eval_terrain(terrain, x_now, y_now)

    sin_gmin = math.sin(p.gamma_min_rad)
    sin_gmax = math.sin(p.gamma_max_rad)

    alt_cmd = intent_alt_m[idx]
    is_agl = intent_alt_mode[idx] == int(AltMode.AGL)

    # ASL altitude tracking
    alt_err_asl = alt_cmd - z_now
    gamma_cmd_asl = np.arcsin(np.clip(p.k_alt * alt_err_asl / v_turn, sin_gmin, sin_gmax))

    # AGL lookahead terrain-following controller
    if np.any(is_agl):
        alt_err_agl = (terr_now + alt_cmd) - z_now
        gamma_cmd_agl = np.arcsin(np.clip(p.k_alt * alt_err_agl / v_turn, sin_gmin, sin_gmax))
        cpsi = np.cos(psi_new)
        spsi = np.sin(psi_new)
        for t_look in p.lookahead_times_s:
            d_look = np.maximum(v * t_look, 1.0)
            terr_ahead = _eval_terrain(terrain, x_now + d_look * cpsi, y_now + d_look * spsi)
            gamma_req = np.arctan2((terr_ahead + alt_cmd) - z_now, d_look)
            gamma_cmd_agl = np.maximum(gamma_cmd_agl, gamma_req)
        gamma_cmd_agl = np.clip(gamma_cmd_agl, p.gamma_min_rad, p.gamma_max_rad)
        gamma_cmd = np.where(is_agl, gamma_cmd_agl, gamma_cmd_asl)
    else:
        gamma_cmd = gamma_cmd_asl

    alpha_gamma = 1.0 - math.exp(-dt / p.tau_gamma_s) if p.tau_gamma_s > 0.0 else 1.0
    gamma_new = np.clip(
        gamma + alpha_gamma * (gamma_cmd - gamma),
        p.gamma_min_rad,
        p.gamma_max_rad,
    )

    # 3. 3-DOF Energy-Maneuverability & first-order throttle lag (tau_T)
    n_new = np.clip(1.0 / np.maximum(np.cos(phi_new), 1e-3), 1.0, n_max_safe)
    d0 = p.kd0 * v * v
    di = p.kdi * (n_new * n_new) / np.maximum(v * v, p.v_min_mps * p.v_min_mps)
    drag = d0 + di

    v_des = np.clip(intent_speed_mps[idx], p.v_min_mps, p.v_max_mps)
    a_cmd = p.k_v * (v_des - v)
    t_req = drag + p.mass_kg * (a_cmd + G0 * np.sin(gamma_new))
    has_energy = e > 0.0
    throttle_cmd = np.where(has_energy, np.clip(t_req / p.max_thrust_n, 0.0, 1.0), 0.0)

    alpha_t = 1.0 - math.exp(-dt / p.tau_throttle_s) if p.tau_throttle_s > 0.0 else 1.0
    throttle_cur = throttle_state[idx]
    throttle_new = np.where(
        has_energy,
        throttle_cur + alpha_t * (throttle_cmd - throttle_cur),
        0.0,
    )
    throttle_state[idx] = throttle_new

    thrust = throttle_new * p.max_thrust_n
    v_dot = (thrust - drag) / p.mass_kg - G0 * np.sin(gamma_new)
    v_new = np.clip(v + v_dot * dt, p.v_min_mps, p.v_max_mps)

    burn = (p.energy_burn_idle_per_s + p.energy_burn_thrust_per_s * throttle_new) * dt
    e_new = np.maximum(0.0, e - np.where(has_energy, burn, 0.0))

    # 4. Kinematics integration (with optional wind) and CFIT check (NO altitude clamping)
    cg = np.cos(gamma_new)
    v_gnd = np.empty((idx.size, 3), dtype=np.float64)
    v_gnd[:, 0] = v_new * cg * np.cos(psi_new)
    v_gnd[:, 1] = v_new * cg * np.sin(psi_new)
    v_gnd[:, 2] = v_new * np.sin(gamma_new)
    if wind is not None:
        v_gnd += wind[idx]

    pos_new = pos[idx] + v_gnd * dt

    pos[idx] = pos_new
    vel[idx] = v_gnd
    rpy[idx, 0] = phi_new
    rpy[idx, 1] = gamma_new
    rpy[idx, 2] = psi_new
    speed[idx] = v_new
    load_factor_g[idx] = n_new
    energy[idx] = e_new.astype(np.float32)

    terr_after = _eval_terrain(terrain, pos_new[:, 0], pos_new[:, 1])
    terrain_contact[idx] |= pos_new[:, 2] <= terr_after


def _step_fixed_wing_scalar(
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
    throttle_state: NDArray[np.float64],
    throttle_initialized: NDArray[np.bool_],
    slots: list[int],
    dt: float,
    terrain: GridTerrain | None,
    wind: NDArray[np.float64] | None,
    prev_pos: NDArray[np.float64] | None,
    p: FixedWingParams,
) -> None:
    """Fast scalar math kernel for small active fixed-wing slot counts."""
    n_max_safe = p.n_max if p.n_max > 1.0 else 1.0
    acos_nmax = math.acos(1.0 / n_max_safe)
    phi_lim = p.phi_max_rad if p.phi_max_rad < acos_nmax else acos_nmax
    max_dphi = p.roll_rate_max_rad_s * dt
    psi_dot_max = p.psi_dot_max_rad_s
    k_psi = p.k_psi
    k_alt = p.k_alt
    k_v = p.k_v
    kd0 = p.kd0
    kdi = p.kdi
    mass_kg = p.mass_kg
    inv_mass = 1.0 / mass_kg
    max_thrust = p.max_thrust_n
    inv_max_thrust = 1.0 / max_thrust
    v_min = p.v_min_mps
    v_max = p.v_max_mps
    v_min_sq = v_min * v_min
    gamma_min = p.gamma_min_rad
    gamma_max = p.gamma_max_rad
    sin_gmin = math.sin(gamma_min)
    sin_gmax = math.sin(gamma_max)
    alpha_gamma = 1.0 - math.exp(-dt / p.tau_gamma_s) if p.tau_gamma_s > 0.0 else 1.0
    alpha_t = 1.0 - math.exp(-dt / p.tau_throttle_s) if p.tau_throttle_s > 0.0 else 1.0
    burn_idle = p.energy_burn_idle_per_s
    burn_thrust = p.energy_burn_thrust_per_s
    agl_mode = int(AltMode.AGL)
    lookahead_times = p.lookahead_times_s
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

        phi = float(rpy[k, 0])
        gamma = float(rpy[k, 1])
        psi = float(rpy[k, 2])
        v = float(speed[k])
        if v < 1e-3:
            v = 1e-3
        e = float(energy[k])

        if not throttle_initialized[k]:
            v_u = v if v > v_min else v_min
            c_phi = math.cos(phi)
            if c_phi < 0.1:
                c_phi = 0.1
            n_u = 1.0 / c_phi
            if n_u < 1.0:
                n_u = 1.0
            elif n_u > p.n_max:
                n_u = p.n_max
            t_trim = (
                kd0 * v_u * v_u
                + kdi * (n_u * n_u) / (v_u * v_u)
                + mass_kg * G0 * math.sin(gamma)
            )
            thr_u = t_trim * inv_max_thrust
            if thr_u < 0.0:
                thr_u = 0.0
            elif thr_u > 1.0:
                thr_u = 1.0
            throttle_state[k] = thr_u
            throttle_initialized[k] = True

        # 1. Heading control -> roll angle command
        psi_err = (float(intent_heading_rad[k]) - psi + _PI) % _TWO_PI - _PI
        if psi_err <= -_PI:
            psi_err += _TWO_PI
        psi_dot_cmd = k_psi * psi_err
        if psi_dot_cmd > psi_dot_max:
            psi_dot_cmd = psi_dot_max
        elif psi_dot_cmd < -psi_dot_max:
            psi_dot_cmd = -psi_dot_max

        phi_cmd = math.atan(-v * psi_dot_cmd * inv_g0)
        if phi_cmd > phi_lim:
            phi_cmd = phi_lim
        elif phi_cmd < -phi_lim:
            phi_cmd = -phi_lim

        dphi = phi_cmd - phi
        if dphi > max_dphi:
            dphi = max_dphi
        elif dphi < -max_dphi:
            dphi = -max_dphi
        phi_new = phi + dphi
        if phi_new > phi_lim:
            phi_new = phi_lim
        elif phi_new < -phi_lim:
            phi_new = -phi_lim

        v_turn = v if v > v_min else v_min
        psi_dot = -G0 * math.tan(phi_new) / v_turn
        psi_new = (psi + psi_dot * dt + _PI) % _TWO_PI - _PI
        if psi_new <= -_PI:
            psi_new += _TWO_PI

        # 2. Altitude / Lookahead terrain-following & first-order pitch lag
        alt_cmd = float(intent_alt_m[k])
        if int(intent_alt_mode[k]) == agl_mode:
            terr_now = elev_fn(x_now, y_now) if elev_fn is not None else 0.0
            arg = k_alt * ((terr_now + alt_cmd) - z_now) / v_turn
            if arg < sin_gmin:
                arg = sin_gmin
            elif arg > sin_gmax:
                arg = sin_gmax
            gamma_cmd = math.asin(arg)
            cpsi = math.cos(psi_new)
            spsi = math.sin(psi_new)
            for t_look in lookahead_times:
                d_look = v * t_look
                if d_look < 1.0:
                    d_look = 1.0
                terr_ahead = (
                    elev_fn(x_now + d_look * cpsi, y_now + d_look * spsi)
                    if elev_fn is not None
                    else 0.0
                )
                g_req = math.atan2((terr_ahead + alt_cmd) - z_now, d_look)
                if g_req > gamma_cmd:
                    gamma_cmd = g_req
            if gamma_cmd < gamma_min:
                gamma_cmd = gamma_min
            elif gamma_cmd > gamma_max:
                gamma_cmd = gamma_max
        else:
            arg = k_alt * (alt_cmd - z_now) / v_turn
            if arg < sin_gmin:
                arg = sin_gmin
            elif arg > sin_gmax:
                arg = sin_gmax
            gamma_cmd = math.asin(arg)

        gamma_new = gamma + alpha_gamma * (gamma_cmd - gamma)
        if gamma_new < gamma_min:
            gamma_new = gamma_min
        elif gamma_new > gamma_max:
            gamma_new = gamma_max

        # 3. Energy-maneuverability & first-order throttle lag
        c_phi_new = math.cos(phi_new)
        if c_phi_new < 1e-3:
            c_phi_new = 1e-3
        n_new = 1.0 / c_phi_new
        if n_new < 1.0:
            n_new = 1.0
        elif n_new > n_max_safe:
            n_new = n_max_safe

        v_sq = v * v
        drag = kd0 * v_sq + kdi * (n_new * n_new) / (v_sq if v_sq > v_min_sq else v_min_sq)

        v_des = float(intent_speed_mps[k])
        if v_des < v_min:
            v_des = v_min
        elif v_des > v_max:
            v_des = v_max
        sin_gn = math.sin(gamma_new)
        if e > 0.0:
            t_req = drag + mass_kg * (k_v * (v_des - v) + G0 * sin_gn)
            thr_cmd = t_req * inv_max_thrust
            if thr_cmd < 0.0:
                thr_cmd = 0.0
            elif thr_cmd > 1.0:
                thr_cmd = 1.0
            thr_cur = float(throttle_state[k])
            thr_new = thr_cur + alpha_t * (thr_cmd - thr_cur)
            e_new = e - (burn_idle + burn_thrust * thr_new) * dt
            if e_new < 0.0:
                e_new = 0.0
        else:
            thr_new = 0.0
            e_new = 0.0
        throttle_state[k] = thr_new

        thrust = thr_new * max_thrust
        v_dot = (thrust - drag) * inv_mass - G0 * sin_gn
        v_new = v + v_dot * dt
        if v_new < v_min:
            v_new = v_min
        elif v_new > v_max:
            v_new = v_max

        # 4. Kinematics integration & CFIT check
        cg = math.cos(gamma_new)
        vx = v_new * cg * math.cos(psi_new)
        vy = v_new * cg * math.sin(psi_new)
        vz = v_new * sin_gn
        if has_wind:
            vx += float(wind[k, 0])
            vy += float(wind[k, 1])
            vz += float(wind[k, 2])

        x_new = x_now + vx * dt
        y_new = y_now + vy * dt
        z_new = z_now + vz * dt

        pos[k, 0] = x_new
        pos[k, 1] = y_new
        pos[k, 2] = z_new
        vel[k, 0] = vx
        vel[k, 1] = vy
        vel[k, 2] = vz
        rpy[k, 0] = phi_new
        rpy[k, 1] = gamma_new
        rpy[k, 2] = psi_new
        speed[k] = v_new
        load_factor_g[k] = n_new
        energy[k] = e_new

        terr_after = elev_fn(x_new, y_new) if elev_fn is not None else 0.0
        if z_new <= terr_after:
            terrain_contact[k] = True


@register_platform(PlatformType.AIR_FIXED_WING)
@dataclass
class FixedWingPlatform:
    """Registered AIR_FIXED_WING mobility model wrapping `step_fixed_wing`."""

    params: FixedWingParams = field(default_factory=FixedWingParams)
    actuator_state: FixedWingActuatorState = field(
        default_factory=FixedWingActuatorState.create
    )

    def reset(self) -> None:
        """Reset per-slot internal throttle actuator state for a new episode."""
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
        """Advance all active AIR_FIXED_WING slots in `idx` by `dt` seconds."""
        if idx.size == 0:
            return
        if idx.size <= 16 and (terrain is None or isinstance(terrain, GridTerrain)):
            pos = state.pos
            prev_pos = state.prev_pos
            vel = state.vel
            nav_pos = state.nav_pos
            nav_vel = state.nav_vel
            jammed_arr = state.gnss_jammed
            step_fixed_wing(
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
                throttle_state=self.actuator_state.throttle,
                throttle_initialized=self.actuator_state.initialized,
                idx=idx,
                dt=dt,
                terrain=terrain,
                wind=wind,
                prev_pos=prev_pos,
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
        step_fixed_wing(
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
            throttle_state=self.actuator_state.throttle,
            throttle_initialized=self.actuator_state.initialized,
            idx=idx,
            dt=dt,
            terrain=terrain,
            wind=wind,
            prev_pos=None,
            params=self.params,
        )
        # Nominal GNSS tracks truth; jammed slots preserve accumulated INS drift offset
        delta_pos = state.pos[idx] - state.prev_pos[idx]
        jammed = state.gnss_jammed[idx]
        state.nav_pos[idx] = np.where(
            jammed[:, None],
            state.nav_pos[idx] + delta_pos,
            state.pos[idx],
        )
        state.nav_vel[idx] = state.vel[idx]

