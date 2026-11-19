"""AIR_FIXED_WING 3-DOF energy-maneuverability + actuator lag + AGL terrain-follow + CFIT (SPEC §4.1)."""

from __future__ import annotations

import numpy as np

from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.enums import AltMode, Mode, PlatformType
from cuas_sim.core.registries import register_platform

G = 9.80665


@register_platform("AIR_FIXED_WING")
class FixedWingModel:
    platform_type = PlatformType.FIXED_WING

    def __init__(
        self,
        mass_kg: float = 25.0,
        wing_area_m2: float = 1.2,
        cd0: float = 0.035,
        k_induced: float = 0.06,
        thrust_max_n: float = 120.0,
        v_min: float = 18.0,
        v_max: float = 55.0,
        n_max: float = 4.0,
        phi_dot_max: float = 1.2,
        tau_gamma: float = 0.4,
        tau_throttle: float = 0.5,
        climb_rate_max: float = 8.0,
        dive_gamma_max_rad: float = 1.05,  # ~60 deg terminal dive (loitering-munition class)
        look_ahead_s: float = 2.0,
        energy_drain_per_s: float = 1.0 / 1800.0,
    ):
        self.m = mass_kg
        self.S = wing_area_m2
        self.cd0 = cd0
        self.k = k_induced
        self.Tmax = thrust_max_n
        self.vmin = v_min
        self.vmax = v_max
        self.nmax = n_max
        self.phi_dot_max = phi_dot_max
        self.tau_g = tau_gamma
        self.tau_T = tau_throttle
        self.climb_max = climb_rate_max
        self.dive_gamma_max = dive_gamma_max_rad
        self.look_ahead_s = look_ahead_s
        self.e_drain = energy_drain_per_s

    def step(self, state, idx, intents, terrain, wind_xyz, dt: float, events) -> None:
        for k, i in enumerate(idx):
            if not state.alive[i]:
                continue
            intent = intents[k]
            pos = state.pos[i]
            vel = state.vel[i]
            rpy = state.rpy[i]
            v = max(float(np.linalg.norm(vel)), 1.0)
            psi, gamma, phi = float(rpy[2]), float(rpy[1]), float(rpy[0])

            # Desired altitude (ASL / AGL with lookahead)
            if intent.alt_mode == AltMode.AGL:
                look = max(v, 1.0) * self.look_ahead_s
                lx = pos[0] + look * np.cos(psi)
                ly = pos[1] + look * np.sin(psi)
                z_cmd = terrain.elevation(lx, ly) + intent.desired_alt_m
            else:
                z_cmd = intent.desired_alt_m
            dz = z_cmd - pos[2]
            if intent.maneuver_mode == "dive" and intent.gamma_cmd_rad is not None:
                # Terminal dive: geometric flight-path command, bounded by the airframe dive
                # limit (no cruise sink-rate limiter; speed is still capped at v_max below).
                gamma_cmd = float(np.clip(intent.gamma_cmd_rad, -self.dive_gamma_max, 0.6))
            else:
                gamma_cmd = float(np.clip(np.arctan2(dz, max(v, 1.0) * 4.0), -0.6, 0.6))
                # Bound climb/sink rate via gamma
                gamma_cmd = float(np.clip(gamma_cmd, -self.climb_max / v, self.climb_max / v))

            # Heading / bank: yaw convention is CCW, so a positive (CCW) heading error needs
            # a left bank = negative roll (phi) under the body +Y_left convention.
            dpsi = wrap_pi(intent.desired_heading_rad - psi)
            phi_cmd = float(
                np.clip(-np.arctan2(dpsi * v, G * 2.0), -np.arctan(self.nmax), np.arctan(self.nmax))
            )
            dphi = float(np.clip(phi_cmd - phi, -self.phi_dot_max * dt, self.phi_dot_max * dt))
            phi = phi + dphi
            n = 1.0 / max(np.cos(phi), 0.15)
            n = min(n, self.nmax)
            # Coordinated turn: phi > 0 (right wing down) -> clockwise (negative) yaw rate.
            psi_dot = -G * np.tan(phi) / v

            # First-order pitch lag
            gamma += (gamma_cmd - gamma) * (1.0 - np.exp(-dt / self.tau_g))

            # Throttle lag toward desired speed
            T_cmd = float(np.clip((intent.desired_speed_mps - v) / 10.0 + 0.6, 0.0, 1.0))
            state.throttle[i] += (T_cmd - state.throttle[i]) * (1.0 - np.exp(-dt / self.tau_T))
            T = state.throttle[i] * self.Tmax

            # Drag (parasite + induced)
            q = 0.5 * 1.225 * v * v
            D0 = self.cd0 * self.S * q
            Di = self.k * (n * self.m * G) ** 2 / max(q * self.S, 1.0)
            vdot = (T - D0 - Di) / self.m - G * np.sin(gamma)
            v = float(np.clip(v + vdot * dt, self.vmin, self.vmax))

            psi = float(wrap_pi(psi + psi_dot * dt))
            # Ground track includes mean wind
            vg = np.array(
                [
                    v * np.cos(gamma) * np.cos(psi) + wind_xyz[k, 0],
                    v * np.cos(gamma) * np.sin(psi) + wind_xyz[k, 1],
                    v * np.sin(gamma) + wind_xyz[k, 2],
                ]
            )
            pos = pos + vg * dt
            state.pos[i] = pos
            state.vel[i] = vg
            state.rpy[i] = (phi, gamma, psi)
            state.speed[i] = v
            state.load_factor_g[i] = n
            state.energy[i] = max(0.0, float(state.energy[i]) - self.e_drain * dt)
            state.mode[i] = Mode.CRUISE if intent.maneuver_mode != "dive" else Mode.TERMINAL_DIVE
            if not state.gnss_jammed[i]:
                state.nav_pos[i] = pos
                state.nav_vel[i] = vg

            # CFIT: no artificial altitude clamp
            if state.energy[i] <= 0.0:
                state.alive[i] = False
                state.hp[i] = 0.0
                state.mode[i] = Mode.DESTROYED
                events.append({"t": float(state.t + dt), "type": "ENERGY_DEPLETED", "entity_id": int(i)})
                continue
            if pos[2] <= terrain.elevation(pos[0], pos[1]):
                state.alive[i] = False
                state.hp[i] = 0.0
                state.mode[i] = Mode.DESTROYED
                events.append({"t": float(state.t + dt), "type": "CFIT", "entity_id": int(i)})
