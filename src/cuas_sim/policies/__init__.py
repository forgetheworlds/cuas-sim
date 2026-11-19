"""Local autonomous policies.  MUST NOT import cuas_sim.core.state (truth isolation)."""

from __future__ import annotations

# Import baselines so @register_policy decorators fire.  Baselines themselves never import WorldState.
from cuas_sim.policies.baselines import strike as _strike  # noqa: F401
