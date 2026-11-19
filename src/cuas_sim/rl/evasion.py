"""Truth-isolated local-evasion observation / action spaces and the scripted evasion baseline (M4).

Never imports ``cuas_sim.core.state`` or the engine (import-linter contract).  Everything here is a function
of
ownship nav state, the static map AGL, the intel aim point, the Red payload's own seeker state and the noisy
MAWS / RWR reports from ``rl/sensors.py``.

Action (Box[-1, 1]^2), applied ONLY while a threat warning is active (local evasion reflex; otherwise the
scripted mission policy flies unchanged):
  a0 -> heading offset  a0 * 90 deg  relative to the scripted mission heading
  a1 -> altitude offset a1 * 150 m (ASL fixed-wing) / a1 * 60 m (AGL quad, floor 15 m AGL)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cuas_sim.core.enums import AltMode
from cuas_sim.platforms.intent import Intent

OBS_DIM = 20
ACT_DIM = 2
HDG_OFFSET_MAX = np.pi / 2
ALT_OFFSET_ASL = 150.0
ALT_OFFSET_AGL = 60.0
AGL_FLOOR = 15.0


def _rel(a: float, hdg: float) -> tuple[float, float]:
    d = a - hdg
    return float(np.cos(d)), float(np.sin(d))


def build_obs(
    nav_pos, nav_vel, agl: float, aim_xy, rep, is_quad: bool, t_frac: float, committed: bool
) -> np.ndarray:
    o = np.zeros(OBS_DIM, np.float32)
    v = np.asarray(nav_vel, float)
    hdg = float(np.arctan2(v[1], v[0])) if np.linalg.norm(v[:2]) > 0.5 else 0.0
    o[0:3] = v / 40.0
    o[3] = agl / 300.0
    o[4] = float(np.linalg.norm(v)) / 40.0
    d = np.asarray(aim_xy, float)[:2] - np.asarray(nav_pos, float)[:2]
    o[5] = float(np.linalg.norm(d)) / 5000.0
    o[6], o[7] = _rel(float(np.arctan2(d[1], d[0])), hdg)
    if rep.maws:
        o[8] = 1.0
        o[9], o[10] = _rel(rep.maws_az, hdg)
        o[11] = rep.maws_el / (np.pi / 2)
        o[12] = rep.maws_range / 2000.0
        o[13] = rep.maws_closing / 100.0
    if rep.rwr_lock:
        o[14] = 1.0
        o[15], o[16] = _rel(rep.rwr_az, hdg)
    o[17] = 1.0 if is_quad else 0.0
    o[18] = t_frac
    o[19] = 1.0 if committed else 0.0
    return np.clip(o, -5.0, 5.0)


def threat_active(obs: np.ndarray) -> bool:
    return bool(obs[8] > 0.5 or obs[14] > 0.5)


def scripted_action(obs: np.ndarray, t: float) -> np.ndarray:
    """Doctrine-style reflex: beam an approaching interceptor (turn to put it at +/-90 deg, side needing the
    smaller
    turn) and drop toward the terrain; under SHORAD FC lock, weave +/-45 deg (1.5 s half-period) to break the
    gun's
    constant-velocity lead.  No evasion once committed to the terminal dive."""
    a = np.zeros(ACT_DIM, np.float32)
    if obs[19] > 0.5:
        return a
    if obs[8] > 0.5:
        rel = float(np.arctan2(obs[10], obs[9]))  # threat bearing relative to heading
        beam = (
            rel - np.sign(rel if rel != 0 else 1.0) * np.pi / 2
        )  # heading change that puts threat on the beam
        a[0] = float(np.clip(beam / HDG_OFFSET_MAX, -1, 1))
        a[1] = -0.7
    elif obs[14] > 0.5:
        a[0] = 0.5 * float(np.sign(np.sin(np.pi * t / 1.5)) or 1.0)
    return a


def apply_action(
    intent: Intent, action, is_quad: bool, committed: bool, nav_alt_agl: float | None = None
) -> Intent:
    a = np.clip(np.asarray(action, float), -1.0, 1.0)
    new_hdg = float(intent.desired_heading_rad + a[0] * HDG_OFFSET_MAX)
    if intent.alt_mode == int(AltMode.AGL):
        alt = max(AGL_FLOOR, float(intent.desired_alt_m + a[1] * ALT_OFFSET_AGL))
    else:
        alt = float(intent.desired_alt_m + a[1] * ALT_OFFSET_ASL)
    if committed and intent.gamma_cmd_rad is not None:
        return replace(intent, desired_heading_rad=new_hdg)  # keep the committed dive geometry
    return replace(intent, desired_heading_rad=new_hdg, desired_alt_m=alt, maneuver_mode="evade")
