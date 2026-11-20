"""Doctrinal Red waypoint strike policy with terminal dive (TRUTH ISOLATION: no core.state)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import IntentBuffers, OwnshipObs, TacticalPicture
from cuas_sim.core.registries import register_policy
from cuas_sim.policies.deconflict import apply_formation_separation

_ALT_ASL = 0
_ALT_AGL = 1
_MODE_CRUISE = 0
_MODE_NOE = 1
_MODE_DIVING = 2
_MODE_EVADE = 3


def _wrap_pi_scalar(a: float) -> float:
    w = (a + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


@register_policy("red.waypoint_strike")
class RedWaypointStrikePolicy:
    """Follows planned waypoints in AGL/ASL and transitions to terminal dive onto target."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 200.0,
        speed_mps: float = 45.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 90.0))
        self.dive_range_m = float(params.get("dive_range_m", 450.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", max(self.speed_mps, 55.0)))
        self.dive_alt_offset_m = float(params.get("dive_alt_offset_m", 0.0))
        self.target_site: str | None = params.get("target_site")
        self.evade_on_rwr_lock = bool(params.get("evade_on_rwr_lock", False))
        self.noe_mode = bool(params.get("noe", False))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)

    def reset(self) -> None:
        self._wp_idx.fill(0)

    def _resolve_intel_target(
        self,
        nx: float,
        ny: float,
        intel_targets: Sequence[IntelTarget],
    ) -> IntelTarget | None:
        if not intel_targets:
            return None
        if self.target_site is not None:
            for tgt in intel_targets:
                if tgt.name == self.target_site:
                    return tgt
        # Prefer highest DAL weight, tie-break by closest horizontal range
        best: IntelTarget | None = None
        best_score = -1.0
        for tgt in intel_targets:
            d = math.hypot(float(tgt.pos_enu[0]) - nx, float(tgt.pos_enu[1]) - ny)
            score = (float(tgt.dal_weight) + 0.05) / max(d, 100.0)
            if score > best_score:
                best_score = score
                best = tgt
        return best

    def step(
        self,
        obs: OwnshipObs,
        intent: IntentBuffers,
        *,
        intel_targets: Sequence[IntelTarget] = (),
        picture: TacticalPicture | None = None,
    ) -> None:
        _ = picture
        n = int(obs.slots.shape[0])
        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            intel_tgt = self._resolve_intel_target(nx, ny, intel_targets)
            route = list(self.waypoints_xy_m)
            if intel_tgt is not None and (self.target_site is not None or not route):
                ix, iy = float(intel_tgt.pos_enu[0]), float(intel_tgt.pos_enu[1])
                if not route:
                    route.append((ix, iy))
                else:
                    route[-1] = (ix, iy)

            if not route:
                # Hold current heading if no route or target
                vx = float(obs.nav_vel[row, 0])
                vy = float(obs.nav_vel[row, 1])
                heading = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_NOE if self.noe_mode else _MODE_CRUISE
                continue

            wp_i = int(self._wp_idx[slot])
            while wp_i < len(route) - 1:
                wx, wy = route[wp_i]
                if math.hypot(wx - nx, wy - ny) <= self.waypoint_radius_m:
                    wp_i += 1
                else:
                    break
            self._wp_idx[slot] = wp_i

            tx, ty = route[wp_i]
            dx = tx - nx
            dy = ty - ny
            dist = math.hypot(dx, dy)
            heading = math.atan2(dy, dx) if dist > 1e-6 else 0.0

            is_final_leg = wp_i == (len(route) - 1)
            if is_final_leg and dist <= self.dive_range_m:
                target_z = (
                    float(intel_tgt.pos_enu[2])
                    if intel_tgt is not None
                    else float(obs.nav_pos[row, 2]) - self.alt_m
                )
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z + self.dive_alt_offset_m
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            else:
                mode = _MODE_NOE if self.noe_mode else _MODE_CRUISE
                if self.evade_on_rwr_lock and int(obs.rwr_state[row]) == 2:
                    jink_sign = 1.0 if (int(obs.t * 2.0) + slot) % 2 == 0 else -1.0
                    heading = _wrap_pi_scalar(heading + jink_sign * 0.45)
                    mode = _MODE_EVADE
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = mode

        if self.deconflict:
            apply_formation_separation(obs, intent)
