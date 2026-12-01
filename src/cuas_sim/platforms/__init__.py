"""Registered platform mobility models (SPEC §4.1)."""

from __future__ import annotations

from cuas_sim.platforms.fixed_wing import (
    DEFAULT_FIXED_WING_PARAMS,
    FixedWingActuatorState,
    FixedWingParams,
    FixedWingPlatform,
    step_fixed_wing,
)
from cuas_sim.platforms.interceptor import (
    DEFAULT_INTERCEPTOR_PARAMS,
    InterceptorActuatorState,
    InterceptorParams,
    InterceptorPlatform,
    interceptor_kinematics_step,
    step_interceptor_ideal_kernel,
)
from cuas_sim.platforms.quadcopter import QuadcopterPlatform
from cuas_sim.platforms.static_site import StaticSitePlatform, step_static_site
from cuas_sim.platforms.ugv import TrackedUgvPlatform, WheeledUgvPlatform

__all__ = [
    "DEFAULT_FIXED_WING_PARAMS",
    "DEFAULT_INTERCEPTOR_PARAMS",
    "FixedWingActuatorState",
    "FixedWingParams",
    "FixedWingPlatform",
    "InterceptorActuatorState",
    "InterceptorParams",
    "InterceptorPlatform",
    "QuadcopterPlatform",
    "StaticSitePlatform",
    "TrackedUgvPlatform",
    "WheeledUgvPlatform",
    "interceptor_kinematics_step",
    "step_fixed_wing",
    "step_interceptor_ideal_kernel",
    "step_static_site",
]
