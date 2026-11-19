"""Doctrinal baseline Red and Blue policies."""

from __future__ import annotations

from cuas_sim.policies.baselines.blue_interceptor_midcourse import BlueInterceptorMidcoursePolicy
from cuas_sim.policies.baselines.red_isr_orbit import RedIsrOrbitPolicy
from cuas_sim.policies.baselines.red_waypoint_strike import RedWaypointStrikePolicy

__all__ = [
    "BlueInterceptorMidcoursePolicy",
    "RedIsrOrbitPolicy",
    "RedWaypointStrikePolicy",
]
