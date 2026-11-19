"""Reference Red tactics: High-Dive, NOE, Bait+Split (truth-isolated; never import WorldState).

Policies fly midcourse on ownship nav state toward an *intel* aim point (``aim_xy``). Terminal
acquisition and the dive itself are executed by the engine-side Red EO/IR terminal seeker
(``systems/red_terminal.py``), which reads ``aim_xy`` (search basket centre) and
``dive_commit_rad`` (hold altitude until the line-of-sight depression angle to the locked target
exceeds this, then dive) from the policy.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import AltMode
from cuas_sim.core.registries import register_policy
from cuas_sim.platforms.intent import Intent


class _WaypointPolicy:
    def __init__(
        self,
        waypoints,
        alt_mode="ASL",
        speed=35.0,
        capture_m=80.0,
        aim_xy=None,
        dive_commit_rad=0.0,
        start_delay_s=0.0,
    ):
        self.wps = [np.asarray(w, float) for w in waypoints]
        self.alt_mode = AltMode.ASL if alt_mode == "ASL" else AltMode.AGL
        self.speed = float(speed)
        self.capture = capture_m
        self.aim_xy = tuple(aim_xy) if aim_xy is not None else tuple(self.wps[-1][:2])
        self.dive_commit_rad = float(dive_commit_rad)
        self.start_delay_s = float(start_delay_s)
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def _hold(self, nav_pos, nav_vel) -> Intent:
        hdg = float(np.arctan2(nav_vel[1], nav_vel[0])) if np.linalg.norm(nav_vel[:2]) > 1 else 0.0
        return Intent(hdg, float(nav_pos[2]), int(AltMode.ASL), max(self.speed * 0.6, 20.0), "cruise")

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        t = None if obs is None else obs.get("t")
        if t is not None and t < self.start_delay_s:
            return self._hold(nav_pos, nav_vel)
        if self.i >= len(self.wps):
            # Search orbit about the intel aim point at the last waypoint altitude
            wp = self.wps[-1]
            dxy = wp[:2] - nav_pos[:2]
            r = float(np.linalg.norm(dxy))
            base = float(np.arctan2(dxy[1], dxy[0])) if r > 1 else 0.0
            hdg = base + (0.0 if r > 350.0 else np.pi / 2.5)
            return Intent(hdg, float(wp[2]), int(self.alt_mode), self.speed, "cruise")
        wp = self.wps[self.i]
        dxy = wp[:2] - nav_pos[:2]
        if float(np.linalg.norm(dxy)) < self.capture:
            self.i += 1
            return self.act(nav_pos, nav_vel, obs)
        hdg = float(np.arctan2(dxy[1], dxy[0]))
        return Intent(hdg, float(wp[2]), int(self.alt_mode), self.speed, "cruise")


@register_policy("high_dive")
class HighDivePolicy(_WaypointPolicy):
    """High-altitude ingress over the ridge, then a committed steep terminal dive."""

    def __init__(
        self,
        target_xy,
        dive_pitch_rad=0.45,
        cruise_alt=1200.0,
        speed=40.0,
        start_xy=None,
        wave_offset_s=0.0,
        y_offset=0.0,
        **_kw,
    ):
        sx, sy = start_xy or (200.0, 2500.0)
        tx, ty = target_xy
        wps = [
            [0.5 * (sx + tx), sy + y_offset, cruise_alt],
            [tx - 600.0, ty + 0.5 * y_offset, cruise_alt],
            [tx, ty, cruise_alt],
        ]
        super().__init__(
            wps,
            "ASL",
            speed,
            100.0,
            aim_xy=(tx, ty),
            dive_commit_rad=dive_pitch_rad,
            start_delay_s=wave_offset_s,
        )


@register_policy("noe")
class NOEPolicy(_WaypointPolicy):
    """Nap-of-earth AGL terrain following along the valley axis (masked from the ridge radar)."""

    def __init__(
        self, target_xy, agl_m=60.0, speed=32.0, start_xy=None, y_offset=0.0, wave_offset_s=0.0, **_kw
    ):
        sx, sy = start_xy or (200.0, 2500.0)
        tx, ty = target_xy
        wps = [
            [sx + 800, sy + y_offset, agl_m],
            [0.5 * (sx + tx), ty + y_offset, agl_m],
            [tx - 300, ty + 0.5 * y_offset, agl_m],
            [tx, ty, agl_m],
        ]
        super().__init__(
            wps, "AGL", speed, 70.0, aim_xy=(tx, ty), dive_commit_rad=0.0, start_delay_s=wave_offset_s
        )


@register_policy("bait")
class BaitPolicy(_WaypointPolicy):
    """High-RCS radiating decoy on an obvious high route to draw interceptors."""

    def __init__(self, target_xy, speed=28.0, alt=1100.0, start_xy=None, y_offset=400.0, **_kw):
        sx, sy = start_xy or (200.0, 2500.0)
        tx, ty = target_xy
        wps = [
            [sx + 1000, sy + y_offset, alt],
            [tx - 500, ty + y_offset * 0.5, alt],
            [tx, ty + 200, alt * 0.9],
        ]
        super().__init__(wps, "ASL", speed, 90.0)


@register_policy("bait_split_strike")
class BaitSplitStrikePolicy(_WaypointPolicy):
    """Strike element of Bait+Split: delayed, laterally offset low ingress after the bait."""

    def __init__(
        self, target_xy, delay_s=15.0, agl_m=80.0, speed=36.0, start_xy=None, y_offset=-250.0, **_kw
    ):
        sx, sy = start_xy or (200.0, 2500.0)
        tx, ty = target_xy
        wps = [
            [sx + 500, sy + y_offset, agl_m],
            [0.55 * tx + 0.45 * sx, ty + y_offset, agl_m],
            [tx - 300, ty + 0.4 * y_offset, agl_m],
            [tx, ty, agl_m],
        ]
        super().__init__(wps, "AGL", speed, 70.0, aim_xy=(tx, ty), dive_commit_rad=0.0, start_delay_s=delay_s)
