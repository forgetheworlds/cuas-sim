"""Automated Blue layered fire control under standing orders (SPEC §6.1).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

from cuas_sim.command.picture import EffectorView, LaunchOrder, TacticalPicture
from cuas_sim.command.schemas import BlueDefenseOrder
from cuas_sim.systems.guidance import can_engage

__all__ = ["EffectorView", "LaunchOrder", "TacticalPicture", "BlueDefenseOrder", "can_engage"]
