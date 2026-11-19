"""AIR_QUADCOPTER: anisotropic 3-DOF multirotor + attitude lag + CFIT (SPEC §4.1)."""

from __future__ import annotations

import numpy as np

from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.enums import AltMode, Mode, PlatformType
from cuas_sim.core.registries import register_platform

G = 9.80665


@register_platform("AIR_QUADCOPTER")
class QuadcopterModel:
    platform_type = PlatformType.QUAD

    def __init__(
        self,
        theta_max_rad: float = np.deg2rad(45.0),
        tw_max: float = 2.2,
        descent_rate_max: float = 6.0,
        dive_descent_max: float = 20.0,  # FPV terminal dive (powered descent)
        tau_att: float = 0.25,
        # a_drag = -k |v_air| v_air, k = rho*CdA/(2m) ~ 1.225*0.04/(2*2 kg) ~ 0.012 1/m
        drag_coeff: float = 0.012,
        look_ahead_s: float = 1.5,
        energy_hover_per_s: float = 1.0 / 900.0,
        v_max: float = 32.0,
    ):
        self.theta_max = theta_max_rad
        self.tw_max = tw_max
        self.desc_max = descent_rate_max
        self.dive_desc_max = dive_descent_max
        self.tau = tau_att
        self.cd = drag_coeff
        self.look_ahead_s = look_ahead_s
        self.e_hover = energy_hover_per_s
        self.vmax = v_max
        # Achieved tilt accel state (attitude lag), indexed by slot via WorldState.accel_lat

    def step(self, state, idx, intents, terrain, wind_xyz, dt: float, events) -> None:
        a_xy_max = G * np.tan(self.theta_max)
        a_up_max = (self.tw_max - 1.0) * G
        for k, i in enumerate(idx):
            if not state.alive[i]:
                continue
            intent = intents[k]
            pos = state.pos[i].copy()
            vel = state.vel[i].copy()
            # Desired altitude
            if intent.alt_mode == AltMode.AGL:
                look = max(float(np.linalg.norm(vel[:2])), 1.0) * self.look_ahead_s
                hdg = (
                    float(np.arctan2(vel[1], vel[0]))
                    if np.linalg.norm(vel[:2]) > 0.5
                    else intent.desired_heading_rad
                )
                z_cmd = (
                    terrain.elevation(pos[0] + look * np.cos(hdg), pos[1] + look * np.sin(hdg))
                    + intent.desired_alt_m
                )
            else:
                z_cmd = intent.desired_alt_m
            # Horizontal velocity command toward heading / speed
            spd = float(np.clip(intent.desired_speed_mps, 0.0, self.vmax))
            v_des = np.array(
                [spd * np.cos(intent.desired_heading_rad), spd * np.sin(intent.desired_heading_rad), 0.0]
            )
            # Vertical: P on altitude error, clamp descent
            diving = intent.maneuver_mode == "dive" and intent.gamma_cmd_rad is not None
            if diving:
                # Terminal dive: follow the commanded flight-path angle at the commanded speed
                g = float(intent.gamma_cmd_rad)
                v_des[:2] *= np.cos(g)
                vz_cmd = float(np.clip(spd * np.sin(g), -self.dive_desc_max, a_up_max))
            else:
                vz_cmd = float(np.clip(z_cmd - pos[2], -self.desc_max, a_up_max))
            v_des[2] = vz_cmd
            # Desired accel from velocity error (incl. wind-relative)
            v_air = vel - wind_xyz[k]
            drag = -self.cd * v_air * np.linalg.norm(v_air)
            # Velocity-loop P command + drag feed-forward; actual drag is applied as a force below
            a_cmd = (v_des - vel) * 1.5 - drag
            # Anisotropic limits
            a_xy = a_cmd[:2]
            nxy = float(np.linalg.norm(a_xy))
            if nxy > a_xy_max:
                a_xy = a_xy * (a_xy_max / nxy)
            a_z = float(np.clip(a_cmd[2], -G * (1.5 if diving else 0.95), a_up_max))
            a_des = np.array([a_xy[0], a_xy[1], a_z])
            # First-order attitude lag on commanded accel
            state.accel_lat[i] += (a_des - state.accel_lat[i]) * (1.0 - np.exp(-dt / self.tau))
            a = state.accel_lat[i]
            vel = vel + (a + drag) * dt
            # Speed clamp
            sp = float(np.linalg.norm(vel))
            if sp > self.vmax:
                vel *= self.vmax / sp
            pos = pos + vel * dt
            # Attitude from accel (tilt) + heading
            phi = float(np.arctan2(-a[1], G + a[2]))  # approx
            theta = float(np.arctan2(a[0], G + a[2]))
            psi = intent.desired_heading_rad if spd > 0.5 else float(state.rpy[i, 2])
            if np.linalg.norm(vel[:2]) > 0.5:
                psi = float(np.arctan2(vel[1], vel[0]))
            state.pos[i] = pos
            state.vel[i] = vel
            state.speed[i] = float(np.linalg.norm(vel))
            state.rpy[i] = (phi, theta, wrap_pi(psi))
            state.load_factor_g[i] = float(np.linalg.norm(a) / G + 1.0)
            # Hover-dominant battery: P ∝ T^{3/2} ~ (g+|a_z|)^{3/2}
            T_over_W = 1.0 + abs(a[2]) / G
            state.energy[i] = max(0.0, float(state.energy[i]) - self.e_hover * (T_over_W**1.5) * dt)
            state.mode[i] = Mode.TERMINAL_DIVE if diving else Mode.CRUISE
            # nav_state filled by comms_ew (GNSS); seed with truth if not jammed this tick yet
            if not state.gnss_jammed[i]:
                state.nav_pos[i] = pos
                state.nav_vel[i] = vel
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
