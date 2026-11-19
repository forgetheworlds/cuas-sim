"""Mean horizontal wind and seeded Ornstein-Uhlenbeck turbulence model (SPEC §3.3)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.schemas import WindConfig

_SLOT_CAPACITY: int = 64


class WindField:
    """Mean horizontal wind + per-slot seeded Ornstein-Uhlenbeck turbulence gusts."""

    def __init__(self, cfg: WindConfig, n_slots: int = _SLOT_CAPACITY) -> None:
        self.cfg = cfg
        self.n_slots = int(n_slots)
        self._mean = np.array(
            [float(cfg.mean_xy_mps[0]), float(cfg.mean_xy_mps[1]), 0.0],
            dtype=np.float64,
        )
        self._gust = np.zeros((self.n_slots, 3), dtype=np.float64)
        self._out = np.zeros((self.n_slots, 3), dtype=np.float64)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Zero turbulence gust buffers deterministically at episode start."""
        _ = rng
        self._gust.fill(0.0)
        self._out.fill(0.0)

    def sample_at(
        self,
        active_mask: NDArray[np.bool_],
        t: float,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """Return `(n_slots, 3)` ENU wind velocity vectors (m/s) for active slots."""
        _ = t
        mask = np.asarray(active_mask, dtype=np.bool_)
        if mask.shape != (self.n_slots,):
            raise ValueError(f"Expected active_mask shape ({self.n_slots},), got {mask.shape}")

        self._out.fill(0.0)
        if not self.cfg.enabled:
            self._gust.fill(0.0)
            return self._out.copy()

        # Clear gust state for inactive entities so recycled slots start clean
        self._gust[~mask] = 0.0

        sigma = float(self.cfg.gust_sigma_mps)
        if sigma > 0.0 and dt > 0.0 and rng is not None:
            n_active = int(np.count_nonzero(mask))
            if n_active > 0:
                tau = max(float(self.cfg.gust_tau_s), 1e-6)
                phi = math.exp(-float(dt) / tau)
                innov_scale = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
                noise = rng.standard_normal((n_active, 3))
                self._gust[mask] = phi * self._gust[mask] + innov_scale * noise

        if np.any(mask):
            self._out[mask] = self._mean[None, :] + self._gust[mask]

        return self._out.copy()
