"""STATIC_SITE: fixed base assets (radar, launcher, defended asset)."""

from __future__ import annotations

from cuas_sim.core.enums import Mode, PlatformType
from cuas_sim.core.registries import register_platform


@register_platform("STATIC_SITE")
class StaticSiteModel:
    platform_type = PlatformType.STATIC

    def step(self, state, idx, intents, terrain, wind_xyz, dt, events) -> None:
        for i in idx:
            if not state.alive[i]:
                continue
            state.vel[i] = 0.0
            state.speed[i] = 0.0
            state.mode[i] = Mode.CRUISE
            state.nav_pos[i] = state.pos[i]
            state.nav_vel[i] = 0.0
