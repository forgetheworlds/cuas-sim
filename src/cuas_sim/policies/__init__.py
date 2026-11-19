"""Local autonomous policies.  MUST NOT import cuas_sim.core.state (truth isolation)."""

from __future__ import annotations

from cuas_sim.policies.baselines import strike as _strike  # noqa: F401
from cuas_sim.policies.baselines import tactics as _tactics  # noqa: F401
from cuas_sim.policies.baselines import ugv_route as _ugv_route  # noqa: F401
