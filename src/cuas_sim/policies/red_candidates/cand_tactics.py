"""Writable candidate policy family for the AI red-teaming loop (SPEC §6.4).

Truth-isolated: imports only enums, the registry, Intent and the baseline waypoint policy (import-linter
sandbox contract).  Terminal acquisition/dive is the engine's Red EO/IR seeker; these policies own
ingress geometry, timing and altitude band.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.registries import register_policy
from cuas_sim.policies.baselines.tactics import _WaypointPolicy


@register_policy("cand_strike")
class CandidateStrikePolicy(_WaypointPolicy):
    """Strike with tunable ingress: lateral dogleg, approach azimuth to an initial point (IP), altitude band.

    profile="high": ASL cruise at ``alt`` then committed dive at ``dive_commit_rad``.
    profile="low":  AGL terrain following at ``alt`` (dive commit 0 → shallow terminal run-in).
    """

    def __init__(
        self,
        target_xy,
        start_xy=None,
        speed=40.0,
        profile="high",
        alt=1150.0,
        dogleg_y=0.0,
        approach_az_deg=180.0,
        ip_dist_m=900.0,
        delay_s=0.0,
        dive_commit_rad=0.45,
        **_kw,
    ):
        sx, sy = start_xy or (1800.0, 2500.0)
        tx, ty = target_xy
        az = np.deg2rad(float(approach_az_deg))
        ipx, ipy = tx + ip_dist_m * np.cos(az), ty + ip_dist_m * np.sin(az)
        midx = 0.5 * (sx + ipx)
        wps = [[midx, sy + float(dogleg_y), alt], [ipx, ipy, alt], [tx, ty, alt]]
        high = str(profile) == "high"
        super().__init__(
            wps,
            "ASL" if high else "AGL",
            speed,
            90.0,
            aim_xy=(tx, ty),
            dive_commit_rad=float(dive_commit_rad) if high else 0.0,
            start_delay_s=delay_s,
        )


@register_policy("cand_decoy")
class CandidateDecoyPolicy(_WaypointPolicy):
    """Radiating decoy: flies an obvious high route toward a sector and orbits near the defended area."""

    def __init__(
        self,
        target_xy,
        start_xy=None,
        speed=30.0,
        alt=1150.0,
        lateral_m=350.0,
        delay_s=0.0,
        standoff_m=400.0,
        **_kw,
    ):
        sx, sy = start_xy or (1800.0, 2900.0)
        tx, ty = target_xy
        wps = [
            [0.5 * (sx + tx), sy + 0.5 * float(lateral_m), alt],
            [tx - float(standoff_m), ty + float(lateral_m), alt],
        ]
        super().__init__(wps, "ASL", speed, 90.0, aim_xy=None, start_delay_s=delay_s)
        self.aim_xy = None  # decoys never take a terminal lock
