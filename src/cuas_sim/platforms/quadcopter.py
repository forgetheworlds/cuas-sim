"""AIR_QUADCOPTER stub (activated in Milestone 1)."""

from __future__ import annotations

from cuas_sim.core.enums import PlatformType
from cuas_sim.core.registries import register_platform


@register_platform("AIR_QUADCOPTER")
class QuadcopterModel:
    platform_type = PlatformType.QUAD

    def step(self, *args, **kwargs):
        raise NotImplementedError("AIR_QUADCOPTER is Milestone 1")
