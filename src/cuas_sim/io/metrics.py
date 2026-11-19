"""MOEs, CER, CRN paired confidence intervals, and optional Stone Soup OSPA/SIAP (SPEC §6.2).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE
from cuas_sim.systems.guidance import can_engage

__all__ = ["MODEL_VALIDITY_ENVELOPE", "can_engage"]
