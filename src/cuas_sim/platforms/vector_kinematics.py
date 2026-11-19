"""Vectorised 3-DOF kinematics for profile-calibrated airframes (M5-scale kernel; docs/CALIBRATION.md).

Legacy (profile-less) entities keep the per-slot ``FixedWingModel`` / ``QuadcopterModel`` loops so M0-M5 evidence
stays bit-identical.  Entities spawned with ``airframe: <profile>`` are integrated here, all slots at once, with
per-slot parameter arrays filled from ``platforms.profiles``:

Fixed wing (point-mass energy model):
    vdot = a_T * throttle - k(v) * v^2 * (1 + 0.2 (n^2 - 1)) - g sin(gamma)
    k_level = a_T / v_max^2   (full throttle level flight tops out at v_max)
    k_dive  = g sin(60 deg) / v_dive^2  (power-off ~60 deg dive settles near the reported terminal-dive speed)
  so a Shahed-class OWA cruises at ~50 m/s and *accelerates* to ~90 m/s in its terminal dive instead of being
  clamped at the cruise v_max (legacy behaviour).  Coordinated, bank-limited, roll-rate-limited turns; first-order
  pitch / throttle lags; climb-rate cap; CFIT; fuel/battery depletion at the profile endurance.
Multirotor (FPV): tilt-limited horizontal acceleration, T/W-limited climb, quadratic drag fitted so the max-tilt
  level speed equals the profile v_max; battery drain ~ (T/W)^1.5 (hover) with a forward-flight term, normalised to
  the profile endurance at cruise.  RF-link loss (comms_ew) cuts throttle (Betaflight stage-1) and, after the guard
  time, disarms: the airframe then falls ballistically (a ground burst if the warhead fuzes on impact).
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import AltMode, Mode
from cuas_sim.platforms.profiles import AirframeProfile

G = 9.80665
_SIN60 = float(np.sin(np.deg2rad(60.0)))


def wrap_pi_vec(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class ProfileTable:
    """Per-slot airframe parameters (NaN / 0 for slots without a profile)."""

    FIELDS = ("v_cruise", "v_max", "v_min", "v_dive", "a_thrust", "bank_max_rad", "roll_rate", "climb_max",
              "dive_gamma_max", "tw_max", "tilt_max_rad", "endurance_s", "vuln_area_m2", "eo_dim_m", "aim_sigma_m")

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.has = np.zeros(self.capacity, bool)
        self.names: dict[int, str] = {}
        self.coord = np.zeros(self.capacity, bool)  # coordinate-guided terminal (GNSS/INS aimpoint)
        for f in self.FIELDS:
            setattr(self, f, np.zeros(self.capacity))

    def reset(self) -> None:
        self.__init__(self.capacity)

    def set(self, i: int, p: AirframeProfile) -> None:
        self.has[i] = True
        self.names[i] = p.name
        self.coord[i] = p.terminal == "coordinate"
        for f in self.FIELDS:
            getattr(self, f)[i] = float(getattr(p, f))


def _intent_arrays(intents):
    n = len(intents)
    hdg = np.empty(n)
    alt = np.empty(n)
    agl = np.zeros(n, bool)
    spd = np.empty(n)
    dive = np.zeros(n, bool)
    gcmd = np.zeros(n)
    for k, it in enumerate(intents):
        hdg[k] = it.desired_heading_rad
        alt[k] = it.desired_alt_m
        agl[k] = it.alt_mode == AltMode.AGL
        spd[k] = it.desired_speed_mps
        if it.maneuver_mode == "dive" and it.gamma_cmd_rad is not None:
            dive[k] = True
            gcmd[k] = it.gamma_cmd_rad
    return hdg, alt, agl, spd, dive, gcmd


def _kill(state, idx, kind: str, t: float, events) -> None:
    if idx.size == 0:
        return
    state.alive[idx] = False
    state.hp[idx] = 0.0
    state.mode[idx] = Mode.DESTROYED
    for i in idx:
        events.append({"t": t, "type": kind, "entity_id": int(i)})


def step_fixed_wing_vec(state, idx, intents, terrain, wind_xyz, dt: float, events, P: ProfileTable) -> None:
    if idx.size == 0:
        return
    hdg_c, alt_c, agl, spd_c, dive, gcmd = _intent_arrays(intents)
    pos = state.pos[idx].copy()
    phi = state.rpy[idx, 0].copy()
    gamma = state.rpy[idx, 1].copy()
    psi = state.rpy[idx, 2].copy()
    v = np.maximum(state.speed[idx], 1.0)
    vmax, vmin, vdive, aT = P.v_max[idx], P.v_min[idx], P.v_dive[idx], P.a_thrust[idx]
    # Desired altitude (AGL look-ahead terrain following or ASL)
    look = v * 2.0
    zt_ahead = np.asarray(terrain.elevation(pos[:, 0] + look * np.cos(psi), pos[:, 1] + look * np.sin(psi)), float)
    z_cmd = np.where(agl, zt_ahead + alt_c, alt_c)
    dz = z_cmd - pos[:, 2]
    g_cr = np.clip(np.arctan2(dz, v * 4.0), -0.6, 0.6)
    climb = P.climb_max[idx]
    g_cr = np.clip(g_cr, -np.maximum(climb, 6.0) / v, climb / v)
    g_dv = np.clip(gcmd, -P.dive_gamma_max[idx], 0.6)
    gamma_cmd = np.where(dive, g_dv, g_cr)
    # Bank-to-turn (CCW yaw positive; left bank = negative roll under body +Y left)
    bmax = P.bank_max_rad[idx]
    dpsi = wrap_pi_vec(hdg_c - psi)
    phi_cmd = np.clip(-np.arctan2(dpsi * v, G * 2.0), -bmax, bmax)
    rr = P.roll_rate[idx] * dt
    phi = phi + np.clip(phi_cmd - phi, -rr, rr)
    n = np.minimum(1.0 / np.maximum(np.cos(phi), 0.15), 1.0 / np.cos(bmax) + 1e-9)
    psi_dot = -G * np.tan(phi) / v
    gamma = gamma + (gamma_cmd - gamma) * (1.0 - np.exp(-dt / 0.6))
    # Throttle: feed-forward level-flight drag + P on speed error; power-off in a committed dive
    k_lvl = aT / np.maximum(vmax * vmax, 1.0)
    k_dv = G * _SIN60 / np.maximum(vdive * vdive, 1.0)
    vd = np.clip(spd_c, vmin, vmax)
    T_cmd = np.clip((k_lvl * vd * vd + G * np.sin(gamma)) / np.maximum(aT, 1e-6) + (vd - v) / 5.0, 0.0, 1.0)
    T_cmd = np.where(dive, 0.0, T_cmd)
    thr = state.throttle[idx] + (T_cmd - state.throttle[idx]) * (1.0 - np.exp(-dt / 0.5))
    k = np.where(dive, np.minimum(k_dv, k_lvl), k_lvl)
    vdot = aT * thr - k * v * v * (1.0 + 0.2 * (n * n - 1.0)) - G * np.sin(gamma)
    v = np.clip(v + vdot * dt, vmin, 1.15 * np.maximum(vdive, vmax))
    psi = wrap_pi_vec(psi + psi_dot * dt)
    vg = np.stack([v * np.cos(gamma) * np.cos(psi), v * np.cos(gamma) * np.sin(psi), v * np.sin(gamma)], axis=1)
    vg = vg + wind_xyz
    pos = pos + vg * dt
    state.pos[idx] = pos
    state.vel[idx] = vg
    state.rpy[idx] = np.stack([phi, gamma, psi], axis=1)
    state.speed[idx] = v
    state.load_factor_g[idx] = n
    state.throttle[idx] = thr
    thr_cru = np.clip(k_lvl * P.v_cruise[idx] ** 2 / np.maximum(aT, 1e-6), 0.2, 1.0)
    drain = (0.3 + 0.7 * thr / thr_cru) / np.maximum(P.endurance_s[idx], 1.0)
    state.energy[idx] = np.maximum(0.0, state.energy[idx] - drain * dt)
    state.mode[idx] = np.where(dive, Mode.TERMINAL_DIVE, Mode.CRUISE)
    ok = ~state.gnss_jammed[idx]
    state.nav_pos[idx[ok]] = pos[ok]
    state.nav_vel[idx[ok]] = vg[ok]
    t1 = float(state.t + dt)
    dead_e = state.energy[idx] <= 0.0
    _kill(state, idx[dead_e], "ENERGY_DEPLETED", t1, events)
    zt = np.asarray(terrain.elevation(pos[:, 0], pos[:, 1]), float)
    _kill(state, idx[~dead_e & (pos[:, 2] <= zt)], "CFIT", t1, events)


def step_quad_vec(state, idx, intents, terrain, wind_xyz, dt: float, events, P: ProfileTable,
                  throttle_cut: np.ndarray | None = None) -> None:
    if idx.size == 0:
        return
    hdg_c, alt_c, agl, spd_c, dive, gcmd = _intent_arrays(intents)
    pos = state.pos[idx].copy()
    vel = state.vel[idx].copy()
    tilt = P.tilt_max_rad[idx]
    vmax = P.v_max[idx]
    a_xy_max = G * np.tan(tilt)
    a_up_max = (P.tw_max[idx] - 1.0) * G
    cd = a_xy_max / np.maximum(vmax * vmax, 1.0)  # drag fitted: max-tilt level speed == v_max
    sp_xy = np.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2)
    hdg_v = np.where(sp_xy > 0.5, np.arctan2(vel[:, 1], vel[:, 0]), hdg_c)
    look = np.maximum(sp_xy, 1.0) * 1.5
    zt_ahead = np.asarray(terrain.elevation(pos[:, 0] + look * np.cos(hdg_v), pos[:, 1] + look * np.sin(hdg_v)), float)
    z_cmd = np.where(agl, zt_ahead + alt_c, alt_c)
    spd = np.clip(spd_c, 0.0, vmax)
    v_des = np.stack([spd * np.cos(hdg_c), spd * np.sin(hdg_c), np.zeros_like(spd)], axis=1)
    cg = np.cos(gcmd)
    v_des[dive, 0] *= cg[dive]
    v_des[dive, 1] *= cg[dive]
    vz_dive = np.clip(spd * np.sin(gcmd), -P.v_dive[idx], a_up_max)
    vz_cr = np.clip(z_cmd - pos[:, 2], -8.0, np.minimum(a_up_max, P.climb_max[idx]))
    v_des[:, 2] = np.where(dive, vz_dive, vz_cr)
    v_air = vel - wind_xyz
    drag = -cd[:, None] * v_air * np.linalg.norm(v_air, axis=1, keepdims=True)
    a_cmd = (v_des - vel) * 1.5 - drag
    nxy = np.linalg.norm(a_cmd[:, :2], axis=1)
    sc = np.where(nxy > a_xy_max, a_xy_max / np.maximum(nxy, 1e-9), 1.0)
    a_cmd[:, :2] *= sc[:, None]
    a_cmd[:, 2] = np.clip(a_cmd[:, 2], -G * np.where(dive, 1.5, 0.95), a_up_max)
    acc = state.accel_lat[idx]
    acc = acc + (a_cmd - acc) * (1.0 - np.exp(-dt / 0.15))
    cut = np.zeros(idx.size, bool) if throttle_cut is None else throttle_cut[idx]
    acc[cut] = (0.0, 0.0, -G)  # motors at zero throttle / disarmed: free fall + drag
    state.accel_lat[idx] = acc
    vel = vel + (acc + drag) * dt
    sp = np.linalg.norm(vel, axis=1)
    vlim = np.where(dive, np.maximum(P.v_dive[idx], vmax), vmax)
    over = (sp > vlim) & ~cut
    vel[over] *= (vlim[over] / sp[over])[:, None]
    pos = pos + vel * dt
    phi = np.arctan2(-acc[:, 1], G + acc[:, 2])
    theta = np.arctan2(acc[:, 0], G + acc[:, 2])
    spn = np.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2)
    psi = np.where(spn > 0.5, np.arctan2(vel[:, 1], vel[:, 0]), np.where(spd > 0.5, hdg_c, state.rpy[idx, 2]))
    state.pos[idx] = pos
    state.vel[idx] = vel
    state.speed[idx] = np.linalg.norm(vel, axis=1)
    state.rpy[idx] = np.stack([phi, theta, wrap_pi_vec(psi)], axis=1)
    state.load_factor_g[idx] = np.linalg.norm(acc, axis=1) / G + 1.0
    tw = np.where(cut, 0.0, np.linalg.norm(acc + np.array([0.0, 0.0, G]) - drag, axis=1) / G)
    vc = P.v_cruise[idx]
    fwd = 0.7 + 0.3 * (spn / np.maximum(vc, 1.0)) ** 2
    tw_c = np.sqrt(1.0 + (cd * vc * vc / G) ** 2)  # T/W in steady cruise (normaliser: endurance quoted at cruise)
    drain = (tw ** 1.5) * fwd / (tw_c ** 1.5 * np.maximum(P.endurance_s[idx], 1.0))
    state.energy[idx] = np.maximum(0.0, state.energy[idx] - drain * dt)
    state.mode[idx] = np.where(dive, Mode.TERMINAL_DIVE, Mode.CRUISE)
    ok = ~state.gnss_jammed[idx]
    state.nav_pos[idx[ok]] = pos[ok]
    state.nav_vel[idx[ok]] = vel[ok]
    t1 = float(state.t + dt)
    dead_e = state.energy[idx] <= 0.0
    _kill(state, idx[dead_e], "ENERGY_DEPLETED", t1, events)
    zt = np.asarray(terrain.elevation(pos[:, 0], pos[:, 1]), float)
    _kill(state, idx[~dead_e & (pos[:, 2] <= zt)], "CFIT", t1, events)
