"""Baseline Red fixed-wing strike policy: follow waypoints then terminal dive (truth-isolated).

Reads only ownship nav_state + intent waypoints.  NEVER imports WorldState.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import AltMode
from cuas_sim.core.registries import register_policy
from cuas_sim.platforms.intent import Intent


@register_policy("baseline_strike")
class BaselineStrikePolicy:
    def __init__(
        self,
        waypoints: list[list[float]],
        alt_mode: str = "ASL",
        desired_speed: float = 35.0,
        capture_m: float = 80.0,
    ):
        self.wps = [np.asarray(w, float) for w in waypoints]
        self.alt_mode = AltMode.ASL if alt_mode == "ASL" else AltMode.AGL
        self.speed = desired_speed
        self.capture = capture_m
        self.i = 0
        # Intel aim point for the engine-side Red terminal seeker (last waypoint)
        self.aim_xy = tuple(self.wps[-1][:2]) if self.wps else None

    def reset(self) -> None:
        self.i = 0

    def act(self, nav_pos: np.ndarray, nav_vel: np.ndarray, obs=None) -> Intent:
        if self.i >= len(self.wps):
            # Hold last heading, descend slightly
            hdg = float(np.arctan2(nav_vel[1], nav_vel[0])) if np.linalg.norm(nav_vel[:2]) > 1 else 0.0
            return Intent(hdg, float(nav_pos[2]), int(self.alt_mode), self.speed, "cruise")
        wp = self.wps[self.i]
        dxy = wp[:2] - nav_pos[:2]
        dist = float(np.linalg.norm(dxy))
        if dist < self.capture:
            self.i += 1
            return self.act(nav_pos, nav_vel, obs)
        hdg = float(np.arctan2(dxy[1], dxy[0]))
        alt = float(wp[2]) if wp.shape[0] > 2 else float(nav_pos[2])
        mode = "dive" if self.i == len(self.wps) - 1 else "cruise"
        return Intent(hdg, alt, int(self.alt_mode), self.speed, mode)
