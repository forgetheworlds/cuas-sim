"""Truth-isolated fixed-width padded observation builders (SPEC §2.3).

Observations expose only ownship nav_state + the buffered perceived tactical picture.
This module may import WorldState only for *reading nav_* fields of the ownship slot when
building observations — but policies themselves never import WorldState.  Observation
builders are part of command/, not policies/.
"""

from __future__ import annotations

import numpy as np

OBS_WIDTH = 16  # padded fixed width


def ownship_obs(nav_pos: np.ndarray, nav_vel: np.ndarray, energy: float, hp: float) -> np.ndarray:
    o = np.zeros(OBS_WIDTH, dtype=np.float32)
    o[0:3] = nav_pos
    o[3:6] = nav_vel
    o[6] = energy
    o[7] = hp
    return o


def track_table(authorized_tracks, max_rows: int = 8) -> np.ndarray:
    """Rows: [x,y,z,vx,vy,vz, confirmed_flag, range_proxy] padded to max_rows."""
    tab = np.zeros((max_rows, 8), dtype=np.float32)
    for r, (_, x, _) in enumerate(authorized_tracks):
        if r >= max_rows:
            break
        tab[r, :6] = x
        tab[r, 6] = 1.0
        tab[r, 7] = float(np.linalg.norm(x[:3]))
    return tab
