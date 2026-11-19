"""SHORAD turret stub (full geometric airburst in Milestone 1).

The V&V lead-miss / Pk helpers live in ``systems.endgame`` so M0 analytic tests run without
the turret model.
"""

from __future__ import annotations

from cuas_sim.systems.endgame import airburst_pk, lead_error_from_jink


class ShoradTurret:
    def step(self, *args, **kwargs):
        raise NotImplementedError("SHORAD_TURRET is Milestone 1")


# Re-export V&V helpers
__all__ = ["ShoradTurret", "airburst_pk", "lead_error_from_jink"]
