"""Mean wind + seeded Ornstein-Uhlenbeck gusts per airborne slot (SPEC §3.3).

M0 scenarios default to zero wind; the model is implemented so M1 can switch it on.  When
``gust_sigma_mps == 0`` no random numbers are drawn (the ``wind`` stream stays untouched).
"""

from __future__ import annotations

import numpy as np


class WindModel:
    def __init__(self, mean_mps=(0.0, 0.0), gust_sigma_mps: float = 0.0, gust_tau_s: float = 2.0, n=64):
        self.mean = np.array([mean_mps[0], mean_mps[1], 0.0], dtype=float)
        self.sigma = float(gust_sigma_mps)
        self.tau = float(gust_tau_s)
        self.gust = np.zeros((n, 3))

    def reset(self) -> None:
        self.gust[:] = 0.0

    def step(self, idx: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Advance gusts for slots ``idx``; returns total wind (len(idx), 3)."""
        if self.sigma > 0.0 and idx.size:
            a = dt / self.tau
            noise = rng.standard_normal((idx.size, 3)) * np.array([1.0, 1.0, 0.3])
            self.gust[idx] += -a * self.gust[idx] + self.sigma * np.sqrt(2.0 * a) * noise
        return self.mean[None, :] + self.gust[idx]
