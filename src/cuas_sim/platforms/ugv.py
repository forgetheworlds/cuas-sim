"""GROUND_WHEELED / GROUND_TRACKED stub (activated in Milestone 4)."""

from __future__ import annotations

from cuas_sim.core.enums import PlatformType
from cuas_sim.core.registries import register_platform


@register_platform("GROUND_WHEELED")
class UgvWheeledModel:
    platform_type = PlatformType.UGV_W

    def step(self, *args, **kwargs):
        raise NotImplementedError("UGV platforms are Milestone 4")


@register_platform("GROUND_TRACKED")
class UgvTrackedModel:
    platform_type = PlatformType.UGV_T

    def step(self, *args, **kwargs):
        raise NotImplementedError("UGV platforms are Milestone 4")
