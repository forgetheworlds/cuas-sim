"""Reference Red tactics: High-Dive, NOE, Bait+Split (truth-isolated; never import WorldState)."""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import AltMode
from cuas_sim.core.registries import register_policy
from cuas_sim.platforms.intent import Intent


class _WaypointPolicy:
    def __init__(self, waypoints, alt_mode="ASL", speed=35.0, capture_m=80.0, dive_pitch_rad=0.0):
        self.wps = [np.asarray(w, float) for w in waypoints]
        self.alt_mode = AltMode.ASL if alt_mode == "ASL" else AltMode.AGL
        self.speed = speed
        self.capture = capture_m
        self.dive_pitch = dive_pitch_rad
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        if self.i >= len(self.wps):
            # Keep pressing last waypoint (terminal attack) rather than holding altitude
            wp = self.wps[-1]
            dxy = wp[:2] - nav_pos[:2]
            hdg = float(np.arctan2(dxy[1], dxy[0])) if np.linalg.norm(dxy) > 1 else (
                float(np.arctan2(nav_vel[1], nav_vel[0])) if np.linalg.norm(nav_vel[:2]) > 1 else 0.0
            )
            alt = float(wp[2]) if wp.shape[0] > 2 else float(nav_pos[2])
            return Intent(hdg, alt, int(self.alt_mode), self.speed, "dive")
        wp = self.wps[self.i]
        dxy = wp[:2] - nav_pos[:2]
        dist = float(np.linalg.norm(dxy))
        if dist < self.capture:
            self.i += 1
            return self.act(nav_pos, nav_vel, obs)
        hdg = float(np.arctan2(dxy[1], dxy[0]))
        alt = float(wp[2]) if wp.shape[0] > 2 else float(nav_pos[2])
        mode = "dive" if self.i >= len(self.wps) - 1 else "cruise"
        if mode == "dive" and self.dive_pitch > 0:
            # Lower commanded altitude to steepen dive
            alt = alt - 50.0 * self.dive_pitch
        return Intent(hdg, alt, int(self.alt_mode), self.speed, mode)


@register_policy("high_dive")
class HighDivePolicy(_WaypointPolicy):
    """High altitude ingress then steep terminal dive."""

    def __init__(self, target_xy, dive_pitch_rad=0.45, cruise_alt=1200.0, speed=40.0, start_xy=None):
        sx, sy = (start_xy or (200.0, 2500.0))
        tx, ty = target_xy
        wps = [
            [0.4 * tx + 0.6 * sx, sy, cruise_alt],
            [0.75 * tx + 0.25 * sx, ty, cruise_alt * 0.85],
            [tx - 150, ty, cruise_alt * 0.45],
            [tx, ty, 40.0],  # absolute low terminal (ASL proxy; FW ASL mode)
        ]
        super().__init__(wps, "ASL", speed, 100.0, dive_pitch_rad)


@register_policy("noe")
class NOEPolicy(_WaypointPolicy):
    """Nap-of-earth AGL terrain following along valley axis."""

    def __init__(self, target_xy, agl_m=60.0, speed=32.0, start_xy=None, y_offset=0.0):
        sx, sy = (start_xy or (200.0, 2500.0))
        tx, ty = target_xy
        sy = sy + y_offset
        wps = [
            [sx + 800, sy, agl_m],
            [0.5 * (sx + tx), sy, agl_m],
            [tx - 200, ty, agl_m],
            [tx, ty, max(30.0, agl_m * 0.5)],
        ]
        super().__init__(wps, "AGL", speed, 70.0, 0.2)


@register_policy("bait")
class BaitPolicy(_WaypointPolicy):
    """High-RCS decoy: radiate and take an obvious high route to draw fire."""

    def __init__(self, target_xy, speed=28.0, alt=1100.0, start_xy=None, y_offset=400.0):
        sx, sy = (start_xy or (200.0, 2500.0))
        tx, ty = target_xy
        wps = [[sx + 1000, sy + y_offset, alt], [tx - 500, ty + y_offset * 0.5, alt], [tx, ty + 200, alt * 0.7]]
        super().__init__(wps, "ASL", speed, 90.0)


@register_policy("bait_split_strike")
class BaitSplitStrikePolicy(_WaypointPolicy):
    """Strike element of Bait+Split: delayed low/offset ingress after bait draws attention."""

    def __init__(self, target_xy, delay_s=15.0, agl_m=80.0, speed=36.0, start_xy=None, y_offset=-250.0):
        self.delay_s = delay_s
        self.t0 = None
        sx, sy = (start_xy or (200.0, 2500.0))
        tx, ty = target_xy
        wps = [
            [sx + 500, sy + y_offset, agl_m],
            [0.55 * tx + 0.45 * sx, ty + y_offset, agl_m],
            [tx, ty, 40.0],
        ]
        super().__init__(wps, "AGL", speed, 70.0)

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        # obs may carry mission time; if absent, always move
        t = None if obs is None else obs.get("t")
        if t is not None and self.t0 is None:
            self.t0 = t
        if t is not None and self.t0 is not None and (t - self.t0) < self.delay_s:
            # Loiter / hold
            return Intent(float(np.arctan2(nav_vel[1], nav_vel[0]) if np.linalg.norm(nav_vel[:2]) > 1 else 0.0),
                          float(nav_pos[2]), int(self.alt_mode), max(self.speed * 0.4, 15.0), "cruise")
        return super().act(nav_pos, nav_vel, obs)
