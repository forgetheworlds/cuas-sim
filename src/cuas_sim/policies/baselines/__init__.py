"""Doctrinal baseline Red and Blue policies."""

from __future__ import annotations

from cuas_sim.policies.baselines.blue_interceptor_midcourse import BlueInterceptorMidcoursePolicy
from cuas_sim.policies.baselines.red_bait_and_split import RedBaitAndSplitPolicy
from cuas_sim.policies.baselines.red_high_dive import RedHighDivePolicy
from cuas_sim.policies.baselines.red_isr_orbit import RedIsrOrbitPolicy
from cuas_sim.policies.baselines.red_noe import RedNoePolicy
from cuas_sim.policies.baselines.red_waypoint_strike import RedWaypointStrikePolicy
from cuas_sim.policies.baselines.ugv_route import BlueUgvPatrolPolicy, RedUgvAstarPolicy
from cuas_sim.policies.mlp_policy import RolePolicyRouter  # noqa: E402  # registers red.modular_mlp

__all__ = [
    "BlueInterceptorMidcoursePolicy",
    "BlueUgvPatrolPolicy",
    "RedBaitAndSplitPolicy",
    "RedHighDivePolicy",
    "RedIsrOrbitPolicy",
    "RedNoePolicy",
    "RedUgvAstarPolicy",
    "RedWaypointStrikePolicy",
    "RolePolicyRouter",
]
