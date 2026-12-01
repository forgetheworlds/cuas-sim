"""Truth-isolated UGV macro waypoint-following policies (TRUTH ISOLATION: no core.state)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import IntentBuffers, OwnshipObs, TacticalPicture
from cuas_sim.core.registries import register_policy
from cuas_sim.terrain.traversability import TraversabilityGrid, astar_route

_ALT_AGL: int = 1
_MODE_CRUISE: int = 0
_MODE_HOLD: int = 5
_MODE_TERMINAL: int = 6
_MAX_SLOTS: int = 64


def _wrap_pi_scalar(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


def _coerce_waypoints(raw: Any) -> tuple[tuple[float, float], ...]:
    if not raw:
        return ()
    return tuple((float(pt[0]), float(pt[1])) for pt in raw)


def compute_ugv_astar_waypoints(
    traversability: TraversabilityGrid,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    tracked: bool = False,
    max_slope_deg: float | None = None,
    smooth: bool = True,
) -> list[tuple[float, float]]:
    """Compute macro 2D A* waypoints over `TraversabilityGrid` for UGV policies."""
    return astar_route(
        traversability,
        start_xy=start_xy,
        goal_xy=goal_xy,
        max_slope_deg=max_slope_deg,
        tracked=tracked,
        smooth=smooth,
    )


@register_policy("red.ugv_astar")
class RedUgvAstarPolicy:
    """Truth-isolated Red UGV policy following macro 2D A* waypoints via OwnshipObs.nav_pos."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 0.5,
        speed_mps: float = 12.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        _ = alt_mode
        params = dict(policy_params or {})
        raw_wps = (
            params.get("astar_waypoints_xy_m")
            or params.get("macro_waypoints_xy_m")
            or params.get("waypoints_xy_m")
            or waypoints_xy_m
        )
        self.waypoints_xy_m = _coerce_waypoints(raw_wps)
        self.alt_mode = _ALT_AGL
        self.alt_m = float(params.get("chassis_height_m", alt_m))
        self.speed_mps = float(speed_mps)
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 30.0))
        self.goal_radius_m = float(params.get("goal_radius_m", 5.0))
        self.stop_at_goal = bool(params.get("stop_at_goal", True))
        self.target_site: str | None = params.get("target_site")
        self.tracked: bool = bool(params.get("tracked", False))
        self.max_slope_deg: float | None = (
            float(params["max_slope_deg"]) if params.get("max_slope_deg") is not None else None
        )
        self._traversability: TraversabilityGrid | None = params.get("traversability")
        goal_raw = params.get("goal_xy_m")
        self._goal_xy: tuple[float, float] | None = (
            (float(goal_raw[0]), float(goal_raw[1])) if goal_raw is not None else None
        )
        self._wp_idx = np.zeros(_MAX_SLOTS, dtype=np.int32)
        self._slot_routes: dict[int, tuple[tuple[float, float], ...]] = {}

    def reset(self) -> None:
        """Reset per-slot waypoint tracking state for a new episode."""
        self._wp_idx.fill(0)
        self._slot_routes.clear()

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

    def _route_for_slot(
        self,
        slot: int,
        nx: float,
        ny: float,
        intel_targets: Sequence[IntelTarget],
    ) -> tuple[tuple[float, float], ...]:
        if self.waypoints_xy_m:
            return self.waypoints_xy_m
        cached = self._slot_routes.get(slot)
        if cached is not None:
            return cached

        goal = self._goal_xy
        if goal is None:
            tgt = self._resolve_intel_target(nx, ny, intel_targets)
            if tgt is not None:
                goal = (float(tgt.pos_enu[0]), float(tgt.pos_enu[1]))

        if goal is None:
            return ()

        if self._traversability is not None:
            pts = astar_route(
                self._traversability,
                start_xy=(nx, ny),
                goal_xy=goal,
                max_slope_deg=self.max_slope_deg,
                tracked=self.tracked,
            )
            route = tuple((float(px), float(py)) for px, py in pts)
        else:
            route = (goal,)
        self._slot_routes[slot] = route
        return route

    def step(
        self,
        obs: OwnshipObs,
        intent: IntentBuffers,
        *,
        intel_targets: Sequence[IntelTarget] = (),
        picture: TacticalPicture | None = None,
    ) -> None:
        """Issue heading/speed intents along macro A* waypoints using OwnshipObs.nav_pos."""
        _ = picture
        n = int(obs.slots.shape[0])
        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])
            route = self._route_for_slot(slot, nx, ny, intel_targets)

            if not route:
                vx = float(obs.nav_vel[row, 0])
                vy = float(obs.nav_vel[row, 1])
                heading = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = 0.0
                intent.maneuver_mode[slot] = _MODE_HOLD
                continue

            wp_i = int(self._wp_idx[slot])
            if wp_i >= len(route):
                wp_i = len(route) - 1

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
            is_final_leg = wp_i == (len(route) - 1)

            if is_final_leg and self.stop_at_goal and dist <= self.goal_radius_m:
                vx = float(obs.nav_vel[row, 0])
                vy = float(obs.nav_vel[row, 1])
                heading = (
                    math.atan2(dy, dx)
                    if dist > 1e-6
                    else (math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0)
                )
                intent.heading_rad[slot] = _wrap_pi_scalar(heading)
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = 0.0
                intent.maneuver_mode[slot] = _MODE_HOLD
                continue

            heading = math.atan2(dy, dx) if dist > 1e-6 else 0.0
            intent.heading_rad[slot] = _wrap_pi_scalar(heading)
            intent.alt_mode[slot] = self.alt_mode
            intent.alt_m[slot] = self.alt_m
            intent.speed_mps[slot] = self.speed_mps
            intent.maneuver_mode[slot] = _MODE_TERMINAL if is_final_leg else _MODE_CRUISE


@register_policy("blue.ugv_patrol")
class BlueUgvPatrolPolicy:
    """Truth-isolated Blue UGV perimeter patrol policy over macro waypoints."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 0.5,
        speed_mps: float = 10.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        _ = alt_mode
        params = dict(policy_params or {})
        raw_wps = (
            params.get("astar_waypoints_xy_m")
            or params.get("macro_waypoints_xy_m")
            or params.get("waypoints_xy_m")
            or waypoints_xy_m
        )
        self.waypoints_xy_m = _coerce_waypoints(raw_wps)
        self.alt_mode = _ALT_AGL
        self.alt_m = float(params.get("chassis_height_m", alt_m))
        self.speed_mps = float(speed_mps)
        self.waypoint_radius_m = float(params.get("waypoint_radius_m", 25.0))
        self.patrol_mode = str(params.get("patrol_mode", "loop")).lower()
        self._wp_idx = np.zeros(_MAX_SLOTS, dtype=np.int32)
        self._wp_dir = np.ones(_MAX_SLOTS, dtype=np.int8)

    def reset(self) -> None:
        """Reset per-slot patrol waypoint cursor."""
        self._wp_idx.fill(0)
        self._wp_dir.fill(1)

    def step(
        self,
        obs: OwnshipObs,
        intent: IntentBuffers,
        *,
        intel_targets: Sequence[IntelTarget] = (),
        picture: TacticalPicture | None = None,
    ) -> None:
        """Patrol planned ground route using OwnshipObs.nav_pos."""
        _ = (intel_targets, picture)
        n = int(obs.slots.shape[0])
        n_wps = len(self.waypoints_xy_m)
        for row in range(n):
            slot = int(obs.slots[row])
            if slot < 0:
                continue

            if n_wps == 0:
                intent.heading_rad[slot] = 0.0
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = 0.0
                intent.maneuver_mode[slot] = _MODE_HOLD
                continue

            nx = float(obs.nav_pos[row, 0])
            ny = float(obs.nav_pos[row, 1])

            wp_i = int(self._wp_idx[slot]) % n_wps
            if n_wps > 1:
                wx, wy = self.waypoints_xy_m[wp_i]
                if math.hypot(wx - nx, wy - ny) <= self.waypoint_radius_m:
                    if self.patrol_mode == "ping_pong":
                        d = int(self._wp_dir[slot])
                        nxt = wp_i + d
                        if nxt >= n_wps or nxt < 0:
                            d = -d
                            nxt = wp_i + d
                        self._wp_dir[slot] = d
                        wp_i = max(0, min(n_wps - 1, nxt))
                    else:
                        wp_i = (wp_i + 1) % n_wps
                    self._wp_idx[slot] = wp_i

            tx, ty = self.waypoints_xy_m[wp_i]
            dx = tx - nx
            dy = ty - ny
            dist = math.hypot(dx, dy)
            if n_wps == 1 and dist <= self.waypoint_radius_m:
                intent.heading_rad[slot] = 0.0
                intent.alt_mode[slot] = self.alt_mode
                intent.alt_m[slot] = self.alt_m
                intent.speed_mps[slot] = 0.0
                intent.maneuver_mode[slot] = _MODE_HOLD
                continue

            heading = math.atan2(dy, dx) if dist > 1e-6 else 0.0
            intent.heading_rad[slot] = _wrap_pi_scalar(heading)
            intent.alt_mode[slot] = self.alt_mode
            intent.alt_m[slot] = self.alt_m
            intent.speed_mps[slot] = self.speed_mps
            intent.maneuver_mode[slot] = _MODE_CRUISE


__all__ = [
    "BlueUgvPatrolPolicy",
    "RedUgvAstarPolicy",
    "compute_ugv_astar_waypoints",
]
