"""Candidate wave-strike policy: high-dive primary with optional lateral bias (truth-isolated)."""

from __future__ import annotations

from cuas_sim.core.registries import register_policy
from cuas_sim.platforms.intent import Intent
from cuas_sim.policies.baselines.tactics import HighDivePolicy, NOEPolicy


@register_policy("candidate_wave_strike")
class CandidateWaveStrikePolicy:
    """Structural candidate: high-dive onto soft radar with tunable dive/cruise/speed."""

    def __init__(
        self,
        target_xy,
        dive_pitch_rad=0.45,
        cruise_alt=1100.0,
        speed=40.0,
        start_xy=None,
        y_offset=0.0,
        wave_offset_s=0.0,
        **_kw,
    ):
        self._inner = HighDivePolicy(
            target_xy,
            dive_pitch_rad=dive_pitch_rad,
            cruise_alt=cruise_alt,
            speed=speed,
            start_xy=start_xy,
        )
        self.y_offset = float(y_offset)
        self.wave_offset_s = float(wave_offset_s)

    def reset(self) -> None:
        self._inner.reset()

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        t = None if obs is None else obs.get("t")
        if t is not None and t < self.wave_offset_s:
            import numpy as np
            hdg = float(np.arctan2(nav_vel[1], nav_vel[0])) if float(np.linalg.norm(nav_vel[:2])) > 1 else 0.0
            return Intent(hdg, float(nav_pos[2]), 0, max(float(self._inner.speed) * 0.5, 20.0), "cruise")
        return self._inner.act(nav_pos, nav_vel, obs)


@register_policy("candidate_noe_strike")
class CandidateNOEStrikePolicy:
    def __init__(self, target_xy, agl_m=55.0, speed=34.0, start_xy=None, y_offset=0.0, **_kw):
        self._inner = NOEPolicy(
            target_xy, agl_m=agl_m, speed=speed, start_xy=start_xy, y_offset=y_offset
        )

    def reset(self) -> None:
        self._inner.reset()

    def act(self, nav_pos, nav_vel, obs=None) -> Intent:
        return self._inner.act(nav_pos, nav_vel, obs)
