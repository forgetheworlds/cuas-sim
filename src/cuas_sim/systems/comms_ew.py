"""Comms / EW stub for M0 (Friis graph + jammer + GNSS drift activate in M1)."""

from __future__ import annotations


class CommsEWSystem:
    def __init__(self):
        self.links = None

    def reset(self) -> None:
        self.links = None

    def step(self, state, terrain, rng, events) -> None:
        # M0: everyone is linked; no jammer.
        state.comms_linked[state.allocated] = True
        state.gnss_jammed[:] = False
