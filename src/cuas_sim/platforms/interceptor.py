"""AIR_INTERCEPTOR: boost/sustain, first-order autopilot lag, G-limit, ProNav midcourse + seeker (SPEC §4.1).

Guidance acceleration commands come from ``systems.guidance`` (Augmented ProNav on Blue's EKF
track estimate in midcourse; terminal seeker measurements + gated NN association inside FOV).
This module owns only propulsion, lag and kinematics — it never reads target truth.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.enums import Mode, PlatformType
from cuas_sim.core.registries import register_platform

G = 9.80665


@register_platform("AIR_INTERCEPTOR")
class InterceptorModel:
    platform_type = PlatformType.INTERCEPTOR

    def __init__(
        self,
        mass_kg: float = 8.0,
        boost_accel_mps2: float = 80.0,
        boost_time_s: float = 1.5,
        sustain_accel_mps2: float = 5.0,
        sustain_time_s: float = 8.0,
        # a_drag = -k v^2, k = rho*Cd*A/(2m): 8 kg, 0.1 m dia, Cd~0.4 -> ~2.5e-4 1/m.
        # (M0 used 0.004, ~16x too draggy: terminal speed under sustain was ~35 m/s.)
        drag_coeff: float = 0.00025,
        tau_ap: float = 0.15,  # first-order autopilot lag (Zarchan critical)
        g_max: float = 25.0,
        v_launch: float = 40.0,
        energy_drain_boost: float = 0.4,
        energy_drain_sustain: float = 0.05,
    ):
        self.m = mass_kg
        self.a_boost = boost_accel_mps2
        self.t_boost = boost_time_s
        self.a_sustain = sustain_accel_mps2
        self.t_sustain = sustain_time_s
        self.k_drag = drag_coeff
        self.tau = tau_ap
        self.g_max = g_max
        self.v_launch = v_launch
        self.e_boost = energy_drain_boost
        self.e_sustain = energy_drain_sustain

    def step(self, state, idx, intents, terrain, wind_xyz, dt, events, cmd_acc=None) -> None:
        """``cmd_acc`` is (len(idx), 3) commanded lateral + axial acceleration from guidance."""
        if cmd_acc is None:
            cmd_acc = np.zeros((len(idx), 3))
        for k, i in enumerate(idx):
            if not state.alive[i] or state.mode[i] == Mode.STOWED:
                continue
            ft = float(state.flight_time_s[i])
            v = state.vel[i].copy()
            speed = float(np.linalg.norm(v))
            if speed < 1.0:
                # Launch bootstrap: point along commanded accel or +X
                dir0 = cmd_acc[k]
                if np.linalg.norm(dir0) < 1e-6:
                    dir0 = np.array([1.0, 0.0, 0.0])
                v = dir0 / np.linalg.norm(dir0) * self.v_launch
                speed = self.v_launch

            # Axial thrust / coast
            if ft < self.t_boost:
                a_ax = self.a_boost
                state.energy[i] = max(0.0, float(state.energy[i]) - self.e_boost * dt)
            elif ft < self.t_boost + self.t_sustain:
                a_ax = self.a_sustain
                state.energy[i] = max(0.0, float(state.energy[i]) - self.e_sustain * dt)
            else:
                a_ax = 0.0
            unit_v = v / speed
            a_axial = a_ax * unit_v - self.k_drag * speed * speed * unit_v

            # First-order lag on lateral/total commanded accel, G-limited
            amax = self.g_max * G
            cmd = cmd_acc[k]
            cmd_mag = float(np.linalg.norm(cmd))
            if cmd_mag > amax:
                cmd = cmd * (amax / cmd_mag)
            state.accel_lat[i] += (cmd - state.accel_lat[i]) * (1.0 - np.exp(-dt / self.tau))
            a = a_axial + state.accel_lat[i]

            v = (
                v + a * dt + wind_xyz[k] * 0.0
            )  # wind already in ground track for UAVs; keep interceptor inertial
            # Keep interceptor immune to wind for Zarchan V&V purity; M1 may add wind.
            pos = state.pos[i] + v * dt
            speed = float(np.linalg.norm(v))
            # Attitude from velocity
            if speed > 1.0:
                psi = float(np.arctan2(v[1], v[0]))
                gamma = float(np.arcsin(np.clip(v[2] / speed, -1.0, 1.0)))
            else:
                psi = float(state.rpy[i, 2])
                gamma = float(state.rpy[i, 1])
            state.pos[i] = pos
            state.vel[i] = v
            state.speed[i] = speed
            state.rpy[i] = (0.0, gamma, wrap_pi(psi))
            state.load_factor_g[i] = float(np.linalg.norm(state.accel_lat[i])) / G
            state.flight_time_s[i] = ft + dt
            if not state.gnss_jammed[i]:
                state.nav_pos[i] = pos
                state.nav_vel[i] = v

            if pos[2] <= terrain.elevation(pos[0], pos[1]):
                state.alive[i] = False
                state.hp[i] = 0.0
                state.mode[i] = Mode.DESTROYED
                events.append({"t": float(state.t + dt), "type": "CFIT", "entity_id": int(i)})
