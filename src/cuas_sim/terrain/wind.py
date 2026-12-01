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
        self._mean.setflags(write=False)
        self._zero_mean = np.zeros(3, dtype=np.float64)
        self._zero_mean.setflags(write=False)
        self._gust = np.zeros((self.n_slots, 3), dtype=np.float64)
        self._out = np.zeros((self.n_slots, 3), dtype=np.float64)
        self._dirty = False

    @property
    def mean_wind(self) -> NDArray[np.float64]:
        """Read-only `(3,)` ENU mean wind vector `[wx, wy, 0.0]` (m/s)."""
        if not self.cfg.enabled:
            return self._zero_mean
        return self._mean

    @property
    def last_wind(self) -> NDArray[np.float64]:
        """Read-only `(n_slots, 3)` ENU wind velocity vectors from the last sample."""
        view = self._out.view()
        view.setflags(write=False)
        return view

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Zero turbulence gust buffers deterministically at episode start."""
        _ = rng
        self._gust.fill(0.0)
        self._out.fill(0.0)
        self._dirty = False

    def sample_at(
        self,
        active_mask: NDArray[np.bool_],
        t: float,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """Return `(n_slots, 3)` ENU wind velocity vectors (m/s) for active slots."""
        _ = t
        if not self.cfg.enabled:
            if self._dirty:
                self._gust.fill(0.0)
                self._out.fill(0.0)
                self._dirty = False
            return np.zeros((self.n_slots, 3), dtype=np.float64)

        mask = np.asarray(active_mask, dtype=np.bool_)
        if mask.shape != (self.n_slots,):
            raise ValueError(f"Expected active_mask shape ({self.n_slots},), got {mask.shape}")

        self._out.fill(0.0)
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
            self._dirty = True

        return self._out.copy()
