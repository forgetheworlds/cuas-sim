"""Gen 5 precision glideslope strike policy for M2 AI Red-Teaming (truth-isolated)."""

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
_MODE_DIVING = 2
_MODE_EVADE = 3


def _wrap_pi(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


def _select_ranked_target(
    nx: float,
    ny: float,
    intel_targets: Sequence[IntelTarget],
    prefer_rank: int,
) -> IntelTarget | None:
    if not intel_targets:
        return None
    ranked = sorted(
        intel_targets,
        key=lambda tgt: (
            float(tgt.dal_weight),
            -math.hypot(float(tgt.pos_enu[0]) - nx, float(tgt.pos_enu[1]) - ny),
        ),
        reverse=True,
    )
    return ranked[min(max(0, prefer_rank), len(ranked) - 1)]


@register_policy("red.candidate_glideslope_v5")
class RedCandidateGlideslopeV5:
    """Gen 5 precision terminal-envelope strike with RWR jink & overshoot re-attack."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 160.0,
        speed_mps: float = 68.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.cruise_alt_m = float(params.get("cruise_alt_m", self.alt_m))
        self.dive_range_m = float(params.get("dive_range_m", 460.0))
        self.terminal_range_m = float(params.get("terminal_range_m", 110.0))
        self.glide_floor_m = float(params.get("glide_floor_m", 16.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", 82.0))
        self.jink_amp_rad = float(params.get("jink_amp_rad", 0.35))
        self.jink_period_s = max(0.5, float(params.get("jink_period_s", 1.3)))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 150.0))
        self.target_rank_offset = int(params.get("target_rank_offset", 0))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._terminal = np.zeros(64, dtype=np.bool_)
        self._prev_dist = np.full(64, np.inf, dtype=np.float64)
        self._slot_rank: dict[int, int] = {}

    def reset(self) -> None:
        self._wp_idx.fill(0)
        self._terminal.fill(False)
        self._prev_dist.fill(np.inf)
        self._slot_rank.clear()

    def _rank_for_slot(self, slot: int, all_slots: Sequence[int]) -> int:
        if slot not in self._slot_rank:
            for s in sorted(int(x) for x in all_slots if int(x) >= 0):
                if s not in self._slot_rank:
                    self._slot_rank[s] = len(self._slot_rank)
        return self._slot_rank.get(slot, 0)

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
        slot_list = [int(s) for s in obs.slots if int(s) >= 0]
        eff_dive_range = max(
            self.dive_range_m, 1.6 * self.cruise_alt_m, self.terminal_range_m + 60.0
        )

        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            rank = self._rank_for_slot(slot, slot_list)
            # 50% on top DAL target, 25% on rank 1, 25% on rank 2
            mod = (rank + self.target_rank_offset) % 4
            prefer_rank = 0 if mod < 2 else (1 if mod == 2 else 2)
            tgt = _select_ranked_target(nx, ny, intel_targets, prefer_rank)

            route = list(self.waypoints_xy_m)
            if tgt is not None:
                ix, iy = float(tgt.pos_enu[0]), float(tgt.pos_enu[1])
                if not route:
                    route.append((ix, iy))
                else:
                    route[-1] = (ix, iy)

            if not route:
                vx = float(obs.nav_vel[row, 0])
                vy = float(obs.nav_vel[row, 1])
                hdg = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = self.cruise_alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE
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
            dist = math.hypot(tx - nx, ty - ny)
            hdg = math.atan2(ty - ny, tx - nx) if dist > 1e-6 else 0.0
            is_final = wp_i == (len(route) - 1)

            if is_final and bool(self._terminal[slot]) and dist > self._prev_dist[slot] + 20.0:
                # Overshoot recovery: re-climb briefly and swing back onto target
                self._terminal[slot] = False
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = 32.0
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE
            elif is_final and (dist <= self.terminal_range_m or bool(self._terminal[slot])):
                self._terminal[slot] = True
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - 15.0
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            elif is_final and dist <= eff_dive_range:
                span = max(eff_dive_range - self.terminal_range_m, 1.0)
                frac = max(0.0, min(1.0, (dist - self.terminal_range_m) / span))
                glide_agl = self.glide_floor_m + (self.cruise_alt_m - self.glide_floor_m) * frac
                if int(obs.rwr_state[row]) == 2 and dist > 260.0:
                    phase = int(obs.t / self.jink_period_s) + slot
                    sign = 1.0 if (phase % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * 0.40 * self.jink_amp_rad)
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = glide_agl
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            else:
                mode = _MODE_CRUISE
                if int(obs.rwr_state[row]) == 2:
                    phase = int(obs.t / self.jink_period_s) + slot
                    sign = 1.0 if (phase % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * self.jink_amp_rad)
                    mode = _MODE_EVADE
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = self.cruise_alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = mode

            self._prev_dist[slot] = dist

        if self.deconflict:
            apply_formation_separation(obs, intent)
