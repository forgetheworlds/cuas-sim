"""Unified ego-centric ObsEncoder / ActionDecoder for RL and modular policies.

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import OwnshipObs

EGO_OBS_DIM: int = 22
RED_ACT_DIM: int = 3
ISR_CMD_DIM: int = 3

_ALT_AGL = 1
_MODE_CRUISE = 0
_MODE_NOE = 1
_MODE_DIVING = 2


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _heading(vx: float, vy: float) -> float:
    return math.atan2(vy, vx) if (abs(vx) > 1e-6 or abs(vy) > 1e-6) else 0.0


def encode_ego_obs(
    obs: OwnshipObs,
    row: int,
    intel_targets: Sequence[IntelTarget],
    swarm_order: Any = None,
) -> NDArray[np.float32]:
    """Heading-relative 22-dim float32 observation for one ownship row, clipped to [-5, 5]."""
    pos = obs.nav_pos[row]
    vel = obs.nav_vel[row]
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    hdg = _heading(float(vel[0]), float(vel[1]))
    speed = math.hypot(float(vel[0]), float(vel[1]))

    agl = float(obs.agl_m[row]) if obs.agl_m is not None else pz
    ta = obs.terrain_ahead_m[row] if obs.terrain_ahead_m is not None else (0.0, 0.0)
    comms = bool(obs.comms_linked[row])
    rwr_s = int(obs.rwr_state[row])
    rel_rwr = _wrap(float(obs.rwr_bearing_rad[row]) - hdg) if rwr_s > 0 else None

    v = np.zeros(EGO_OBS_DIM, dtype=np.float64)
    v[0] = speed / 200.0
    v[1] = float(vel[2]) / 50.0
    v[2] = agl / 500.0
    v[3] = float(ta[0]) / 300.0
    v[4] = float(ta[1]) / 300.0
    v[5] = float(obs.energy[row])
    v[6] = rwr_s / 2.0
    if rel_rwr is not None:
        v[7], v[8] = math.cos(rel_rwr), math.sin(rel_rwr)
    v[9] = 1.0 if comms else 0.0

    if intel_targets:
        best = min(
            intel_targets,
            key=lambda t: (float(t.pos_enu[0]) - px) ** 2 + (float(t.pos_enu[1]) - py) ** 2,
        )
        dx, dy = float(best.pos_enu[0]) - px, float(best.pos_enu[1]) - py
        rel = _wrap(math.atan2(dy, dx) - hdg)
        v[10], v[11] = math.cos(rel), math.sin(rel)
        v[12] = (float(best.pos_enu[2]) - pz) / 500.0
        v[13] = math.hypot(dx, dy) / 3000.0

    best_d = float("inf")
    mate = None
    for j in range(obs.nav_pos.shape[0]):
        if j == row or int(obs.slots[j]) < 0:
            continue
        d = math.hypot(float(obs.nav_pos[j, 0]) - px, float(obs.nav_pos[j, 1]) - py)
        if d < best_d:
            best_d, mate = d, j
    if mate is None:
        v[16] = 1.0
    else:
        rel = _wrap(
            math.atan2(float(obs.nav_pos[mate, 1]) - py, float(obs.nav_pos[mate, 0]) - px) - hdg
        )
        v[14], v[15] = math.cos(rel), math.sin(rel)
        v[16] = min(best_d / 300.0, 1.0)

    if swarm_order is not None and bool(swarm_order.valid) and comms:
        ox, oy = swarm_order.target_xy
        rel = _wrap(math.atan2(float(oy) - py, float(ox) - px) - hdg)
        v[17] = 1.0
        v[18], v[19] = math.cos(rel), math.sin(rel)
        v[20] = float(swarm_order.flank_offset_m) / 600.0
        v[21] = float(swarm_order.posture) / 2.0

    return np.clip(v, -5.0, 5.0).astype(np.float32)


def decode_red_action(
    action: NDArray[np.float32],
    cur_heading_rad: float,
    *,
    max_speed_mps: float = 70.0,
    min_speed_mps: float = 15.0,
) -> tuple[float, float, int, float, int]:
    """Map a in [-1,1]^3 to (heading_rad, alt_m, alt_mode, speed_mps, maneuver_mode)."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    heading = _wrap(float(cur_heading_rad) + float(a[0]) * 0.5 * math.pi)
    alt_m = max(0.0, 240.0 * (float(a[1]) + 0.85))
    frac = 0.5 * (float(a[2]) + 1.0)
    speed = min_speed_mps + frac * (max_speed_mps - min_speed_mps)
    if alt_m < 15.0:
        mode = _MODE_DIVING
    elif alt_m < 65.0:
        mode = _MODE_NOE
    else:
        mode = _MODE_CRUISE
    return heading, alt_m, _ALT_AGL, speed, mode


__all__ = [
    "EGO_OBS_DIM",
    "ISR_CMD_DIM",
    "RED_ACT_DIM",
    "decode_red_action",
    "encode_ego_obs",
]
