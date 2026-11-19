"""SeedSequence.spawn subsystem stream manager (SPEC §2.5).

Each subsystem owns an independent PCG64 Generator spawned from one master SeedSequence,
so adding draws in one subsystem never perturbs another, enabling Common Random Numbers.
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
    "seeker",  # appended last: spawn order is fixed so earlier streams are unchanged
    "red_terminal",  # M1: Red EO/IR terminal aimpoint error
    "shorad_fc",  # M1: SHORAD organic fire-control tracker noise
    "red_maws",  # M4: Red missile-approach warning / RWR measurement noise (RL observations)
    "installation",  # M5: base structure ignition / fire spread
)


class RngStreams:
    """Holds one ``np.random.Generator`` per subsystem; ``reseed`` rebuilds all deterministically."""

    def __init__(self, master_seed: int):
        self.reseed(master_seed)

    def reseed(self, master_seed: int) -> None:
        self.master_seed = int(master_seed)
        children = np.random.SeedSequence(self.master_seed).spawn(len(SUBSYSTEMS))
        self._gens = {
            name: np.random.Generator(np.random.PCG64(ss)) for name, ss in zip(SUBSYSTEMS, children)
        }
        for name, gen in self._gens.items():
            setattr(self, name, gen)

    def __getitem__(self, name: str) -> np.random.Generator:
        return self._gens[name]
