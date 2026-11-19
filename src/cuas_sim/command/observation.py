"""Truth-isolated fixed-width observation builders for policies and RL (SPEC §2.3, §4).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

from cuas_sim.command.picture import OwnshipObs, TacticalPicture
from cuas_sim.systems.guidance import can_engage

__all__ = ["OwnshipObs", "TacticalPicture", "can_engage"]
