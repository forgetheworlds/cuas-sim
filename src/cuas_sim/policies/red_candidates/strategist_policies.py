"""Truth-isolated candidate Red tactical policies for M2 AI Red-Teaming (no core.state)."""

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


def _wrap_pi(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


def _select_intel_target(
    nx: float,
    ny: float,
    intel_targets: Sequence[IntelTarget],
    target_site: str | None = None,
    prefer_rank: int = 0,
) -> IntelTarget | None:
    if not intel_targets:
        return None
    if target_site is not None:
        for tgt in intel_targets:
            if tgt.name == target_site:
                return tgt
    ranked = sorted(
        intel_targets,
        key=lambda tgt: (
            float(tgt.dal_weight),
            -math.hypot(float(tgt.pos_enu[0]) - nx, float(tgt.pos_enu[1]) - ny),
        ),
        reverse=True,
    )
    return ranked[min(max(0, prefer_rank), len(ranked) - 1)]


@register_policy("red.candidate_direct_v1")
class RedCandidateDirectV1:
    """Gen 1 baseline candidate: single-axis medium-altitude direct strike with terminal dive."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 200.0,
        speed_mps: float = 42.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 100.0))
        self.dive_range_m = float(params.get("dive_range_m", 420.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", 55.0))
        self.dive_offset_m = float(params.get("dive_offset_m", -5.0))
        self.target_site: str | None = params.get("target_site")
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._diving = np.zeros(64, dtype=np.bool_)

    def reset(self) -> None:
        self._wp_idx.fill(0)
        self._diving.fill(False)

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

            tgt = _select_intel_target(nx, ny, intel_targets, self.target_site)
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
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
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

            if is_final and (dist <= self.dive_range_m or bool(self._diving[slot])):
                self._diving[slot] = True
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - self.alt_m
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z + self.dive_offset_m
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            else:
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE

        if self.deconflict:
            apply_formation_separation(obs, intent)


@register_policy("red.candidate_isr_scout_v2")
class RedCandidateIsrScoutV2:
    """Gen 2 standoff ISR scout: orbits high on a flank to refine intel_targets for strike waves."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 380.0,
        speed_mps: float = 22.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.orbit_radius_m = max(120.0, float(params.get("orbit_radius_m", 320.0)))
        self.standoff_x_m = float(params.get("standoff_x_m", -1300.0))
        self.standoff_y_m = float(params.get("standoff_y_m", 480.0))
        self.k_radial = float(params.get("k_radial", 1.2))
        self.evade_on_rwr_lock = bool(params.get("evade_on_rwr_lock", True))

    def reset(self) -> None:
        return None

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

            if self.waypoints_xy_m:
                cx, cy = self.waypoints_xy_m[-1]
            elif intel_targets:
                cx = float(intel_targets[0].pos_enu[0]) + self.standoff_x_m
                cy = float(intel_targets[0].pos_enu[1]) + self.standoff_y_m
            else:
                cx, cy = nx, ny

            rx = nx - cx
            ry = ny - cy
            r = math.hypot(rx, ry)
            urx, ury = (1.0, 0.0) if r < 1e-3 else (rx / r, ry / r)
            utx, uty = -ury, urx
            radial_err = (self.orbit_radius_m - r) / self.orbit_radius_m
            radial_gain = max(-1.5, min(1.5, self.k_radial * radial_err))
            hdg = math.atan2(uty + radial_gain * ury, utx + radial_gain * urx)

            mode = _MODE_CRUISE
            if self.evade_on_rwr_lock and int(obs.rwr_state[row]) == 2:
                beam = _wrap_pi(float(obs.rwr_bearing_rad[row]) + 0.5 * math.pi)
                hdg = _wrap_pi(hdg + 0.35 * _wrap_pi(beam - hdg))
                mode = _MODE_EVADE

            intent.heading_rad[slot] = _wrap_pi(hdg)
            intent.alt_mode[slot] = self.alt_mode
            intent.alt_m[slot] = self.alt_m
            intent.speed_mps[slot] = self.speed_mps
            intent.maneuver_mode[slot] = mode


@register_policy("red.candidate_isr_emcon_v2")
class RedCandidateIsrEmconV2:
    """Gen 2 EMCON strike: tracks live ISR-refined targets, RWR jinks, and CFIT-safe glideslope."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 450.0,
        speed_mps: float = 60.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.cruise_alt_m = float(params.get("cruise_alt_m", self.alt_m))
        self.dive_range_m = float(params.get("dive_range_m", 600.0))
        self.terminal_range_m = float(params.get("terminal_range_m", 170.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", 74.0))
        self.jink_amp_rad = float(params.get("jink_amp_rad", 0.55))
        self.jink_period_s = max(0.5, float(params.get("jink_period_s", 1.8)))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 120.0))
        self.target_site: str | None = params.get("target_site")
        self.split_targets = bool(params.get("split_targets", True))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._terminal = np.zeros(64, dtype=np.bool_)
        self._slot_rank: dict[int, int] = {}

    def reset(self) -> None:
        self._wp_idx.fill(0)
        self._terminal.fill(False)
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

        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            rank = self._rank_for_slot(slot, slot_list)
            prefer_rank = 0
            if self.split_targets and intel_targets:
                prefer_rank = 1 if (rank % 4 == 3 and len(intel_targets) > 1) else 0

            tgt = _select_intel_target(
                nx, ny, intel_targets, self.target_site, prefer_rank=prefer_rank
            )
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

            if is_final and (dist <= self.terminal_range_m or bool(self._terminal[slot])):
                self._terminal[slot] = True
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - 50.0
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z - 1.0
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            elif is_final and dist <= self.dive_range_m:
                frac = max(0.0, min(1.0, dist / max(self.dive_range_m, 1.0)))
                glide_agl = max(16.0, 16.0 + (self.cruise_alt_m - 16.0) * frac)
                if int(obs.rwr_state[row]) == 2:
                    phase = int(obs.t / self.jink_period_s) + slot
                    sign = 1.0 if (phase % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * 0.5 * self.jink_amp_rad)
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

        if self.deconflict:
            apply_formation_separation(obs, intent)


@register_policy("red.candidate_precision_v4")
class RedCandidatePrecisionV4:
    """Gen 4 CFIT-free precision strike: AGL terrain-following down to 45m, ASL +1.5m impact."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 180.0,
        speed_mps: float = 66.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.cruise_alt_m = float(params.get("cruise_alt_m", self.alt_m))
        self.dive_range_m = float(params.get("dive_range_m", 460.0))
        self.terminal_range_m = float(params.get("terminal_range_m", 50.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", 80.0))
        self.jink_amp_rad = float(params.get("jink_amp_rad", 0.38))
        self.jink_period_s = max(0.5, float(params.get("jink_period_s", 1.4)))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 140.0))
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
        eff_dive_range = max(self.dive_range_m, 1.5 * self.cruise_alt_m)

        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            rank = self._rank_for_slot(slot, slot_list)
            # Distribute across top DAL targets: 60% rank 0, 20% rank 1, 20% rank 2
            mod = (rank + self.target_rank_offset) % 5
            prefer_rank = 0 if mod < 3 else (1 if mod == 3 else 2)
            tgt = _select_intel_target(nx, ny, intel_targets, prefer_rank=prefer_rank)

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

            if is_final and dist <= self.terminal_range_m:
                self._terminal[slot] = True
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - 15.0
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z + 1.5
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            elif is_final and bool(self._terminal[slot]) and dist > self._prev_dist[slot] + 15.0:
                # Overshoot guard: climb back to safe AGL and re-attack
                self._terminal[slot] = False
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = 35.0
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_CRUISE
            elif is_final and dist <= eff_dive_range:
                # Smooth AGL glideslope down to 8m AGL at terminal_range_m (CFIT-safe)
                span = max(eff_dive_range - self.terminal_range_m, 1.0)
                frac = max(0.0, min(1.0, (dist - self.terminal_range_m) / span))
                glide_agl = 8.0 + (self.cruise_alt_m - 8.0) * frac
                if int(obs.rwr_state[row]) == 2 and dist > 220.0:
                    phase = int(obs.t / self.jink_period_s) + slot
                    sign = 1.0 if (phase % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * 0.35 * self.jink_amp_rad)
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


@register_policy("red.candidate_quad_noe_v4")
class RedCandidateQuadNoeV4:
    """Gen 4 low-AGL NOE quadcopter finisher: hugs valley clutter floor, dives inside 40m."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 35.0,
        speed_mps: float = 27.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        _ = alt_mode
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.noe_agl_m = max(14.0, float(params.get("noe_agl_m", self.alt_m)))
        self.terminal_range_m = float(params.get("terminal_range_m", 40.0))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 90.0))
        self.target_rank_offset = int(params.get("target_rank_offset", 0))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._slot_rank: dict[int, int] = {}

    def reset(self) -> None:
        self._wp_idx.fill(0)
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
        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])
            rank = self._rank_for_slot(slot, slot_list)
            prefer_rank = (rank + self.target_rank_offset) % 2
            tgt = _select_intel_target(nx, ny, intel_targets, prefer_rank=prefer_rank)

            route = list(self.waypoints_xy_m)
            if tgt is not None:
                ix, iy = float(tgt.pos_enu[0]), float(tgt.pos_enu[1])
                if not route:
                    route.append((ix, iy))
                else:
                    route[-1] = (ix, iy)

            if not route:
                intent.heading_rad[slot] = 0.0
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = self.noe_agl_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_NOE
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

            if is_final and dist <= self.terminal_range_m:
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - 10.0
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z + 1.5
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            else:
                if int(obs.rwr_state[row]) == 2 and dist > 140.0:
                    sign = 1.0 if ((int(obs.t / 1.2) + slot) % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * 0.40)
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_AGL
                intent.alt_m[slot] = self.noe_agl_m
                intent.speed_mps[slot] = self.speed_mps
                intent.maneuver_mode[slot] = _MODE_NOE

        if self.deconflict:
            apply_formation_separation(obs, intent, alt_stagger_m=3.0)


@register_policy("red.candidate_bait_v3")
class RedCandidateBaitV3:
    """Gen 3 RF-emitting decoy bait: weaves down the center axis to soak interceptors & SHORAD."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 240.0,
        speed_mps: float = 54.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.weave_amp_rad = float(params.get("weave_amp_rad", 0.30))
        self.weave_freq_hz = float(params.get("weave_freq_hz", 0.22))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 120.0))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)

    def reset(self) -> None:
        self._wp_idx.fill(0)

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
            tgt = _select_intel_target(nx, ny, intel_targets)
            route = list(self.waypoints_xy_m)
            if tgt is not None:
                ix, iy = float(tgt.pos_enu[0]), float(tgt.pos_enu[1])
                if not route:
                    route.append((ix, iy))
                else:
                    route[-1] = (ix, iy)

            if not route:
                hdg = 0.0
            else:
                wp_i = int(self._wp_idx[slot])
                while wp_i < len(route) - 1:
                    wx, wy = route[wp_i]
                    if math.hypot(wx - nx, wy - ny) <= self.waypoint_radius_m:
                        wp_i += 1
                    else:
                        break
                self._wp_idx[slot] = wp_i
                tx, ty = route[wp_i]
                hdg = math.atan2(ty - ny, tx - nx)

            weave = self.weave_amp_rad * math.sin(
                2.0 * math.pi * self.weave_freq_hz * float(obs.t) + 1.3 * float(slot)
            )
            mode = _MODE_EVADE if int(obs.rwr_state[row]) == 2 else _MODE_CRUISE
            intent.heading_rad[slot] = _wrap_pi(hdg + weave)
            intent.alt_mode[slot] = self.alt_mode
            intent.alt_m[slot] = self.alt_m
            intent.speed_mps[slot] = self.speed_mps
            intent.maneuver_mode[slot] = mode

        if self.deconflict:
            apply_formation_separation(obs, intent)


@register_policy("red.candidate_pincer_v3")
class RedCandidatePincerV3:
    """Gen 3 flank pincer & SEAD strike with physics-coupled dive envelope and RWR homing."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 200.0,
        speed_mps: float = 62.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.cruise_alt_m = float(params.get("cruise_alt_m", self.alt_m))
        self.dive_range_m = float(params.get("dive_range_m", 460.0))
        self.terminal_range_m = float(params.get("terminal_range_m", 160.0))
        self.dive_speed_mps = float(params.get("dive_speed_mps", 78.0))
        self.jink_amp_rad = float(params.get("jink_amp_rad", 0.48))
        self.jink_period_s = max(0.5, float(params.get("jink_period_s", 1.5)))
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 140.0))
        self.sead_rwr_homing = bool(params.get("sead_rwr_homing", False))
        self.sead_range_m = float(params.get("sead_range_m", 1100.0))
        self.target_rank = int(params.get("target_rank", 0))
        self.deconflict = bool(params.get("deconflict", True))
        self._wp_idx = np.zeros(64, dtype=np.int32)
        self._terminal = np.zeros(64, dtype=np.bool_)

    def reset(self) -> None:
        self._wp_idx.fill(0)
        self._terminal.fill(False)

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
        eff_dive_range = max(self.dive_range_m, 1.55 * self.cruise_alt_m)

        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            tgt = _select_intel_target(nx, ny, intel_targets, prefer_rank=self.target_rank)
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

            # SEAD RWR homing overrides noisy/drifted nav heading when radar emitter is illuminated
            if (
                self.sead_rwr_homing
                and is_final
                and int(obs.rwr_state[row]) >= 1
                and dist <= self.sead_range_m
            ):
                hdg = float(obs.rwr_bearing_rad[row])

            if is_final and (dist <= self.terminal_range_m or bool(self._terminal[slot])):
                self._terminal[slot] = True
                target_z = (
                    float(tgt.pos_enu[2])
                    if tgt is not None
                    else float(obs.nav_pos[row, 2]) - 40.0
                )
                intent.heading_rad[slot] = _wrap_pi(hdg)
                intent.alt_mode[slot] = _ALT_ASL
                intent.alt_m[slot] = target_z - 2.0
                intent.speed_mps[slot] = self.dive_speed_mps
                intent.maneuver_mode[slot] = _MODE_DIVING
            elif is_final and dist <= eff_dive_range:
                frac = max(0.0, min(1.0, dist / max(eff_dive_range, 1.0)))
                glide_agl = max(14.0, 14.0 + (self.cruise_alt_m - 14.0) * frac)
                if int(obs.rwr_state[row]) == 2 and not self.sead_rwr_homing:
                    phase = int(obs.t / self.jink_period_s) + slot
                    sign = 1.0 if (phase % 2 == 0) else -1.0
                    hdg = _wrap_pi(hdg + sign * 0.45 * self.jink_amp_rad)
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

        if self.deconflict:
            apply_formation_separation(obs, intent)


