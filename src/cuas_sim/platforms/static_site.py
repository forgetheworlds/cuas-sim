"""STATIC_SITE base asset definitions and vulnerability mapping (SPEC §4.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.core.registries import register_platform
from cuas_sim.core.state import MAX_SLOTS, PlatformType, Role, VulnClass, WorldState

ROLE_DEFAULT_VULN_CLASS: dict[Role, VulnClass] = {
    Role.RADAR_SITE: VulnClass.SOFT_RADAR_TRUCK,
    Role.ESM_SITE: VulnClass.SOFT_RADAR_TRUCK,
    Role.EOIR_SITE: VulnClass.SOFT_RADAR_TRUCK,
    Role.JAMMER_SITE: VulnClass.SOFT_RADAR_TRUCK,
    Role.LAUNCHER_SITE: VulnClass.MEDIUM_VEHICLE,
    Role.SHORAD_SITE: VulnClass.MEDIUM_VEHICLE,
    Role.COMMAND_BUNKER: VulnClass.HARDENED_COMMAND_BUNKER,
}


def default_vuln_class_for_role(role: Role | int | str) -> VulnClass:
    """Return default Hopkinson-Cranz vulnerability class for a Blue static site role."""
    if isinstance(role, str):
        key = role.strip().upper()
        if key == "DAL_ASSET":
            return VulnClass.MEDIUM_VEHICLE
        role_enum = Role[key]
    else:
        role_enum = Role(int(role))
    return ROLE_DEFAULT_VULN_CLASS.get(role_enum, VulnClass.SOFT_RADAR_TRUCK)


def _eval_terrain(
    terrain: Any,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Query terrain elevation for 1D arrays (x, y) across provider/callable interfaces."""
    if terrain is None:
        return np.zeros_like(x, dtype=np.float64)
    if callable(terrain):
        return np.asarray(terrain(x, y), dtype=np.float64)
    if hasattr(terrain, "elevation_array"):
        return np.asarray(terrain.elevation_array(x, y), dtype=np.float64)
    if hasattr(terrain, "elevation"):
        try:
            vals = np.asarray(terrain.elevation(x, y), dtype=np.float64)
            if vals.shape == x.shape:
                return vals
        except (TypeError, ValueError):
            pass
        return np.array(
            [float(terrain.elevation(float(xi), float(yi))) for xi, yi in zip(x, y, strict=True)],
            dtype=np.float64,
        )
    raise TypeError(f"Unsupported terrain object: {type(terrain)!r}")


def step_static_site(
    pos: NDArray[np.float64],
    vel: NDArray[np.float64],
    speed: NDArray[np.float64],
    load_factor_g: NDArray[np.float64],
    cooldown_s: NDArray[np.float32],
    idx: NDArray[np.intp],
    dt: float,
    terrain: Any = None,
    mast_offsets: NDArray[np.float64] | float = 0.0,
    prev_pos: NDArray[np.float64] | None = None,
) -> None:
    """Keep static assets stationary on terrain + mast/offset and decrement cooldowns."""
    if idx.size == 0:
        return
    if prev_pos is not None:
        prev_pos[idx] = pos[idx]

    vel[idx] = 0.0
    speed[idx] = 0.0
    load_factor_g[idx] = 1.0

    if terrain is not None:
        terr = _eval_terrain(terrain, pos[idx, 0], pos[idx, 1])
        if np.ndim(mast_offsets) == 0:
            pos[idx, 2] = terr + float(mast_offsets)
        else:
            pos[idx, 2] = terr + np.asarray(mast_offsets, dtype=np.float64)[idx]

    cooldown_s[idx] = np.maximum(np.float32(0.0), cooldown_s[idx] - np.float32(dt))


@register_platform(PlatformType.STATIC_SITE)
@dataclass
class StaticSitePlatform:
    """Registered STATIC_SITE model keeping base assets grounded and ticking cooldowns."""

    mast_offsets: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(MAX_SLOTS, dtype=np.float64)
    )

    def reset(
        self,
        state: WorldState | None = None,
        terrain: Any = None,
    ) -> None:
        """Reset per-slot vertical offsets from initial state relative to terrain."""
        self.mast_offsets.fill(0.0)
        if state is not None and terrain is not None:
            static_idx = np.flatnonzero(
                state.allocated & (state.platform_type == int(PlatformType.STATIC_SITE))
            )
            if static_idx.size > 0:
                terr = _eval_terrain(terrain, state.pos[static_idx, 0], state.pos[static_idx, 1])
                self.mast_offsets[static_idx] = np.maximum(0.0, state.pos[static_idx, 2] - terr)

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
    ) -> None:
        """Update static site slots: zero velocity, clamp Z to terrain+offset, tick cooldown."""
        _ = (intent, wind)
        if idx.size == 0:
            return
        state.prev_pos[idx] = state.pos[idx]
        step_static_site(
            pos=state.pos,
            vel=state.vel,
            speed=state.speed,
            load_factor_g=state.load_factor_g,
            cooldown_s=state.cooldown_s,
            idx=idx,
            dt=dt,
            terrain=terrain,
            mast_offsets=self.mast_offsets,
            prev_pos=None,
        )
        state.nav_pos[idx] = state.pos[idx]
        state.nav_vel[idx] = 0.0

