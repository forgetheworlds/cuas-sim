"""Unified TerrainProvider protocol and grid/parametric terrain stubs (SPEC §3.1)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class TerrainProvider(Protocol):
    """Unified terrain elevation, surface normal, and bounds query interface."""

    def elevation(
        self,
        x: float | NDArray[np.float64],
        y: float | NDArray[np.float64],
    ) -> float | NDArray[np.float64]: ...

    def surface_normal(self, x: float, y: float) -> NDArray[np.float64]: ...

    def bounds(self) -> tuple[float, float, float, float]: ...
