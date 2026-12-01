"""Subsystem RNG stream manager using SeedSequence + PCG64 (SPEC §2.5).

The order of SUBSYSTEMS is frozen and append-only so Common Random Numbers (CRN)
remain strictly reproducible across simulator versions.
"""

from __future__ import annotations

import numpy as np

SUBSYSTEMS: tuple[str, ...] = (
    "radar",
    "false_plots",
    "comms_ew",
    "gnss_drift",
    "wind",
    "c2_latency",
    "endgame",
    "intel_noise",
    "policies",
    "terrain",
)


class RngStreams:
    """Independent PCG64 RNG streams spawned deterministically per subsystem."""

    radar: np.random.Generator
    false_plots: np.random.Generator
    comms_ew: np.random.Generator
    gnss_drift: np.random.Generator
    wind: np.random.Generator
    c2_latency: np.random.Generator
    endgame: np.random.Generator
    intel_noise: np.random.Generator
    policies: np.random.Generator
    terrain: np.random.Generator

    def __init__(self, master_seed: int) -> None:
        self.master_seed = int(master_seed)
        seq = np.random.SeedSequence(self.master_seed)
        children = seq.spawn(len(SUBSYSTEMS))
        self._streams: dict[str, np.random.Generator] = {}
        for name, child in zip(SUBSYSTEMS, children, strict=True):
            gen = np.random.Generator(np.random.PCG64(child))
            self._streams[name] = gen
            setattr(self, name, gen)

    def get(self, name: str) -> np.random.Generator:
        """Retrieve a subsystem generator by name."""
        return self._streams[name]
