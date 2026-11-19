"""UGV macro-route policy: one-time 2D A* over ``cost[nx, ny]`` + pure-pursuit waypoint following (SPEC §4.1).

Truth-isolated: plans on the static map (``terrain``) and flies on ownship nav state only.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import AltMode
from cuas_sim.core.registries import register_policy
from cuas_sim.platforms.intent import Intent
from cuas_sim.terrain.traversability import cost_grid, plan_route


@register_policy("ugv_route")
class UgvRoutePolicy:
    def __init__(
        self,
        target_xy,
        start_xy=None,
        speed: float = 10.0,
        kind: str = "wheeled",
        lookahead_m: float = 120.0,
        capture_m: float = 40.0,
        **_,
    ):
        self.goal = np.asarray(target_xy, float)[:2]
        self.start = np.asarray(start_xy if start_xy is not None else target_xy, float)[:2]
        self.speed = float(speed)
        self.kind = kind
        self.lookahead = float(lookahead_m)
        self.capture = float(capture_m)
        self.route: list[np.ndarray] = []
        self.i = 0
        self.aim_xy = tuple(self.goal)
        self.dive_commit_rad = 0.0

    def reset(self) -> None:
        self.i = 0

    def plan(self, terrain) -> None:
        cost = cost_grid(terrain, self.kind)
        # pursue at most ~one grid cell ahead so the chord between A* nodes never cuts an impassable corner
        self.lookahead = min(self.lookahead, 1.1 * terrain.res)
        self.capture = min(self.capture, 0.6 * terrain.res)
        self.route = [np.asarray(p, float) for p in plan_route(terrain, cost, self.start, self.goal)]
        self.i = 0

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        p = np.asarray(nav_pos, float)[:2]
        if not self.route:
            d = self.goal - p
            return Intent(float(np.arctan2(d[1], d[0])), 0.0, int(AltMode.AGL), 0.0, "drive")
        # advance along the route: pursue the first waypoint beyond the lookahead circle
        while self.i < len(self.route) - 1 and np.linalg.norm(self.route[self.i] - p) < self.lookahead:
            self.i += 1
        tgt = self.route[self.i]
        d = tgt - p
        done = self.i == len(self.route) - 1 and np.linalg.norm(d) < self.capture
        spd = 0.0 if done else self.speed
        return Intent(float(np.arctan2(d[1], d[0])), 0.0, int(AltMode.AGL), spd, "drive")
