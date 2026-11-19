"""Baseline Blue interceptor midcourse ProNav policy helper (TRUTH ISOLATION: no core.state)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import IntentBuffers, OwnshipObs, TacticalPicture
from cuas_sim.core.registries import register_policy
from cuas_sim.systems.guidance import pn_accel

_ALT_ASL = 0
_MODE_CRUISE = 0


def _wrap_pi_scalar(a: float) -> float:
    w = (a + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


@register_policy("blue.interceptor_midcourse")
class BlueInterceptorMidcoursePolicy:
    """Computes midcourse 3D ProNav guidance from EKF TacticalPicture (no truth access)."""

    def __init__(
        self,
        *,
        pn_nav_gain: float = 4.0,
        policy_params: dict[str, Any] | None = None,
    ) -> None:
        params = dict(policy_params or {})
        self.pn_nav_gain = float(params.get("pn_nav_gain", pn_nav_gain))

    def reset(self) -> None:
        return None

    def compute_accel(
        self,
        own_pos: NDArray[np.float64],
        own_vel: NDArray[np.float64],
        target_pos: NDArray[np.float64],
        target_vel: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute 3D True ProNav acceleration command toward estimated target state."""
        return pn_accel(
            rel_pos=target_pos - own_pos,
            rel_vel=target_vel - own_vel,
            n_prime=self.pn_nav_gain,
        )

    def step(
        self,
        obs: OwnshipObs,
        intent: IntentBuffers,
        *,
        intel_targets: Sequence[IntelTarget] = (),
        picture: TacticalPicture | None = None,
    ) -> None:
        _ = intel_targets
        if picture is None or picture.track_id.shape[0] == 0:
            return
        pos_ext, vel_ext = picture.extrapolate(obs.t)
        for row in range(int(obs.slots.shape[0])):
            slot = int(obs.slots[row])
            if slot < 0:
                continue
            own_p = obs.nav_pos[row]
            own_v = obs.nav_vel[row]
            dists = np.linalg.norm(pos_ext - own_p[None, :], axis=1)
            best_i = int(np.argmin(dists))
            t_p = pos_ext[best_i]
            t_v = vel_ext[best_i]
            _ = self.compute_accel(own_p, own_v, t_p, t_v)
            rel = t_p - own_p
            intent.heading_rad[slot] = _wrap_pi_scalar(math.atan2(float(rel[1]), float(rel[0])))
            intent.alt_mode[slot] = _ALT_ASL
            intent.alt_m[slot] = float(t_p[2])
            intent.speed_mps[slot] = max(float(np.linalg.norm(own_v)), 60.0)
            intent.maneuver_mode[slot] = _MODE_CRUISE
