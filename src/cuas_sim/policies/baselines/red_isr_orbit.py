"""Doctrinal Red ISR orbit/loiter policy (TRUTH ISOLATION: no core.state)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import IntentBuffers, OwnshipObs, TacticalPicture
from cuas_sim.core.registries import register_policy

_ALT_AGL = 1
_MODE_ORBIT = 4


def _wrap_pi_scalar(a: float) -> float:
    w = (a + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


@register_policy("red.isr_orbit")
class RedIsrOrbitPolicy:
    """Loiters/orbits around a standoff center at configured altitude and radius."""

    def __init__(
        self,
        *,
        waypoints_xy_m: Sequence[tuple[float, float]] = (),
        alt_mode: int = _ALT_AGL,
        alt_m: float = 350.0,
        speed_mps: float = 35.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        self.waypoints_xy_m = tuple((float(x), float(y)) for x, y in waypoints_xy_m)
        self.alt_mode = int(alt_mode)
        self.alt_m = float(alt_m)
        self.speed_mps = float(speed_mps)
        params = dict(policy_params or {})
        self.orbit_radius_m = max(100.0, float(params.get("orbit_radius_m", 450.0)))
        self.clockwise = bool(params.get("clockwise", False))
        self.k_radial = float(params.get("k_radial", 1.2))
        raw_center = params.get("orbit_center_xy")
        if raw_center is not None:
            self.orbit_center_xy: tuple[float, float] | None = (
                float(raw_center[0]),
                float(raw_center[1]),
            )
        elif self.waypoints_xy_m:
            self.orbit_center_xy = self.waypoints_xy_m[-1]
        else:
            self.orbit_center_xy = None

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

            if self.orbit_center_xy is not None:
                cx, cy = self.orbit_center_xy
            elif intel_targets:
                # Standoff 1.5 km West of highest-value intel target
                cx = float(intel_targets[0].pos_enu[0]) - 1500.0
                cy = float(intel_targets[0].pos_enu[1])
            else:
                cx, cy = nx, ny

            rx = nx - cx
            ry = ny - cy
            r = math.hypot(rx, ry)
            if r < 1e-3:
                urx, ury = 1.0, 0.0
            else:
                urx, ury = rx / r, ry / r

            # Unit tangent vector (CCW or CW)
            if self.clockwise:
                utx, uty = ury, -urx
            else:
                utx, uty = -ury, urx

            radial_err = (self.orbit_radius_m - r) / self.orbit_radius_m
            radial_gain = max(-1.5, min(1.5, self.k_radial * radial_err))
            dx = utx + radial_gain * urx
            dy = uty + radial_gain * ury
            heading = math.atan2(dy, dx)

            intent.heading_rad[slot] = _wrap_pi_scalar(heading)
            intent.alt_mode[slot] = self.alt_mode
            intent.alt_m[slot] = self.alt_m
            intent.speed_mps[slot] = self.speed_mps
            intent.maneuver_mode[slot] = _MODE_ORBIT
