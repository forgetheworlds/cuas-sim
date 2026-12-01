"""Truth-isolated friendly formation deconfliction helper (no core.state imports)."""

from __future__ import annotations

import math

import numpy as np

from cuas_sim.command.picture import IntentBuffers, OwnshipObs

_MODE_DIVING = 2
_MODE_HOLD = 5
_MODE_TERMINAL = 6
_SKIP_MODES = (_MODE_DIVING, _MODE_HOLD, _MODE_TERMINAL)


def _wrap_pi(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


def apply_formation_separation(
    obs: OwnshipObs,
    intent: IntentBuffers,
    *,
    sep_xy_m: float = 45.0,
    sep_z_m: float = 18.0,
    alt_stagger_m: float = 6.0,
    max_steer_rad: float = 0.55,
) -> None:
    """Apply ownship-only lateral and vertical separation to active teammates.

    Uses strictly ``obs.nav_pos`` and ``obs.slots`` (never ground-truth state).
    Drones in terminal attack / diving / hold maneuver modes are excluded so
    final weapon aimpoints onto targets are preserved.
    """
    n = int(obs.slots.shape[0])
    if n <= 1:
        return

    nav_pos = np.asarray(obs.nav_pos, dtype=np.float64)
    alt_stagger = float(alt_stagger_m)

    # 1. Deterministic per-slot altitude band stagger on non-terminal legs
    if alt_stagger > 0.0:
        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0 or int(intent.maneuver_mode[slot]) in _SKIP_MODES:
                continue
            band = (slot % 5) - 2
            new_alt = float(intent.alt_m[slot]) + band * alt_stagger
            min_floor = 15.0 if int(intent.alt_mode[slot]) == 1 else 25.0
            intent.alt_m[slot] = max(min_floor, new_alt)

    # 2. Pairwise local repulsion from nearby teammates in nav_pos
    sep_xy = max(float(sep_xy_m), 1.0)
    sep_z = max(float(sep_z_m), 1.0)
    max_steer = max(float(max_steer_rad), 0.0)

    headings = np.empty(n, dtype=np.float64)
    z_nudges = np.zeros(n, dtype=np.float64)
    skip_row = [False] * n
    for row in range(n):
        slot = int(obs.slots[row])
        if slot < 0 or int(intent.maneuver_mode[slot]) in _SKIP_MODES:
            skip_row[row] = True
            headings[row] = 0.0
        else:
            headings[row] = float(intent.heading_rad[slot])

    for i in range(n):
        if skip_row[i]:
            continue
        slot_i = int(obs.slots[i])
        xi = float(nav_pos[i, 0])
        yi = float(nav_pos[i, 1])
        zi = float(nav_pos[i, 2])
        hdg_i = float(headings[i])

        rx = 0.0
        ry = 0.0
        z_nudge = 0.0
        for j in range(n):
            if i == j:
                continue
            slot_j = int(obs.slots[j])
            if slot_j < 0:
                continue
            dx = xi - float(nav_pos[j, 0])
            dy = yi - float(nav_pos[j, 1])
            dz = zi - float(nav_pos[j, 2])
            if abs(dz) >= sep_z:
                continue
            d_xy = math.hypot(dx, dy)
            if d_xy >= sep_xy:
                continue
            w = 1.0 - (d_xy / sep_xy)
            if d_xy > 1e-3:
                ux = dx / d_xy
                uy = dy / d_xy
            else:
                sign_Fallback = 1.0 if slot_i > slot_j else -1.0
                ux = -math.sin(hdg_i) * sign_Fallback
                uy = math.cos(hdg_i) * sign_Fallback
            rx += w * ux
            ry += w * uy
            if d_xy < 0.5 * sep_xy:
                z_nudge += (6.0 if slot_i > slot_j else -6.0) * w

        r_mag = math.hypot(rx, ry)
        if r_mag > 1e-6 and max_steer > 0.0:
            rx_n = rx / r_mag
            ry_n = ry / r_mag
            left_x = -math.sin(hdg_i)
            left_y = math.cos(hdg_i)
            lat_dot = rx_n * left_x + ry_n * left_y
            fwd_dot = rx_n * math.cos(hdg_i) + ry_n * math.sin(hdg_i)
            if abs(lat_dot) < 0.15 and fwd_dot < -0.5:
                lat_dot = 0.5 if (slot_i % 2 == 0) else -0.5
            steer = max(-max_steer, min(max_steer, lat_dot * max_steer))
            headings[i] = _wrap_pi(hdg_i + steer)
        z_nudges[i] = z_nudge

    for i in range(n):
        if skip_row[i]:
            continue
        slot_i = int(obs.slots[i])
        intent.heading_rad[slot_i] = float(headings[i])
        if z_nudges[i] != 0.0:
            min_floor = 15.0 if int(intent.alt_mode[slot_i]) == 1 else 25.0
            intent.alt_m[slot_i] = max(min_floor, float(intent.alt_m[slot_i]) + float(z_nudges[i]))
