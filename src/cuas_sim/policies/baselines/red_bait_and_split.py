"""Doctrinal Red Bait-and-Split decoy/flank strike policy (TRUTH ISOLATION: no core.state)."""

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


def _wrap_pi_scalar(a: float) -> float:
    w = (a + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


@register_policy("red.bait_and_split")
class RedBaitAndSplitPolicy:
    """Coordinated decoy-lead ('bait') and azimuth/altitude-staggered ('split') wave policy."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 220.0,
        speed_mps: float = 45.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})

        role_mode = str(params.get("role_mode", "auto")).lower()
        self.is_bait = bool(params.get("is_bait", role_mode == "bait"))
        self.bait_alt_m = float(params.get("bait_alt_m", max(self.alt_m, 250.0)))
        self.weave_amp_rad = float(params.get("weave_amp_rad", 0.20))
        self.weave_freq_hz = float(params.get("weave_freq_hz", 0.15))

        self.split_angle_rad = float(params.get("split_angle_rad", 0.48))
        self.split_alt_delta_m = float(params.get("split_alt_delta_m", 60.0))
        self.converge_range_m = float(params.get("converge_range_m", 1100.0))
        self.dive_range_m = float(params.get("dive_range_m", 400.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", max(self.speed_mps, 58.0)))
        self.dive_alt_offset_m = float(params.get("dive_alt_offset_m", 0.0))
        self.hold_delay_s = float(params.get("hold_delay_s", 0.0))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 100.0))
        self.target_site: str | None = params.get("target_site")
        self.deconflict = bool(params.get("deconflict", True))

        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._converged = np.zeros(64, dtype=np.bool_)
        self._diving = np.zeros(64, dtype=np.bool_)
        self._slot_rank: dict[int, int] = {}

    def reset(self) -> None:
        self._wp_idx.fill(0)
        self._converged.fill(False)
        self._diving.fill(False)
        self._slot_rank.clear()

    def _rank_for_slot(self, slot: int, all_slots: Sequence[int]) -> int:
        if slot not in self._slot_rank:
            for s in sorted(int(x) for x in all_slots if int(x) >= 0):
                if s not in self._slot_rank:
                    self._slot_rank[s] = len(self._slot_rank)
        return self._slot_rank.get(slot, 0)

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
        slot_list = [int(s) for s in obs.slots if int(s) >= 0]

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
                vx = float(obs.nav_vel[row, 0])
                vy = float(obs.nav_vel[row, 1])
                heading = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.bait_alt_m if self.is_bait else self.alt_m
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
            dx = tx - nx
            dy = ty - ny
            dist = math.hypot(dx, dy)
            base_heading = math.atan2(dy, dx) if dist > 1e-6 else 0.0

            if self.is_bait:
                weave = self.weave_amp_rad * math.sin(
                    2.0 * math.pi * self.weave_freq_hz * float(obs.t) + float(slot)
                )
                mode = _MODE_EVADE if int(obs.rwr_state[row]) == 2 else _MODE_CRUISE
                intent.heading_rad[slot] = _wrap_pi_scalar(base_heading + weave)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.bait_alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = mode
                continue

            rank = self._rank_for_slot(slot, slot_list)
            side = 1.0 if (rank % 2 == 0) else -1.0
            band = ((rank // 2) % 3) - 1
            split_alt = max(25.0, self.alt_m + float(band) * self.split_alt_delta_m)

            if float(obs.t) < self.hold_delay_s:
                intent.heading_rad[slot] = _wrap_pi_scalar(base_heading + side * 0.85)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = split_alt
                intent.speed_mps[slot] = max(12.0, 0.55 * self.speed_mps)
                intent.maneuver_mode[slot] = _MODE_CRUISE
                continue

            final_x, final_y = route[-1]
            dist_final = math.hypot(final_x - nx, final_y - ny)
            is_final_leg = wp_i == (len(route) - 1)

            if is_final_leg and (dist_final <= self.dive_range_m or bool(self._diving[slot])):
                self._diving[slot] = True
                self._converged[slot] = True
                target_z = (
                    float(intel_tgt.pos_enu[2])
                    if intel_tgt is not None
                    else float(obs.nav_pos[row, 2]) - self.alt_m
                )
                intent.heading_rad[slot] = _wrap_pi_scalar(base_heading)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z + self.dive_alt_offset_m
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            elif dist_final <= self.converge_range_m or bool(self._converged[slot]):
                self._converged[slot] = True
                intent.heading_rad[slot] = _wrap_pi_scalar(base_heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = split_alt
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE
            else:
                intent.heading_rad[slot] = _wrap_pi_scalar(
                    base_heading + side * self.split_angle_rad
                )
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = split_alt
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE

        if self.deconflict:
            apply_formation_separation(obs, intent)
