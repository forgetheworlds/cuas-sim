"""AIR_QUADCOPTER anisotropic 3-DOF multirotor platform model (SPEC §4.1).

M0 registered stub: full anisotropic multirotor physics (tilt-limited a_xy,
T/W-limited climb, attitude lag, hover power draw) activated in Milestone M1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.core.registries import register_platform
from cuas_sim.core.state import PlatformType, WorldState


@register_platform(PlatformType.AIR_QUADCOPTER)
@dataclass
class QuadcopterPlatform:
    """M0 registered stub for AIR_QUADCOPTER (full physics implemented in M1)."""

    def reset(self) -> None:
        """Reset per-slot internal state for a new episode."""
        return None

    def step(
        self,
        state: WorldState,
        intent: Any,
        idx: NDArray[np.intp],
        dt: float,
        terrain: Any = None,
        wind: NDArray[np.float64] | None = None,
    ) -> None:
        """M0 no-op kinematic stub preserving prev_pos and nav_state consistency."""
        _ = (intent, dt, terrain, wind)
        if idx.size == 0:
            return
        state.prev_pos[idx] = state.pos[idx]
        if not np.all(state.gnss_jammed[idx]):
            nom = idx[~state.gnss_jammed[idx]]
            state.nav_pos[nom] = state.pos[nom]
            state.nav_vel[nom] = state.vel[nom]

