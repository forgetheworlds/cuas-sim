"""Unified engagement gate (can_engage), 3D ProNav, and terminal seeker (SPEC §2.3, §5.4).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.picture import EffectorView, GateResult
from cuas_sim.command.schemas import BlueDefenseOrder, WcsMode


def can_engage(
    effector_state: EffectorView,
    track_state: dict[str, Any] | NDArray[np.float64] | Any,
    defense_order: BlueDefenseOrder,
    terrain: Any = None,
) -> GateResult:
    """Single source of truth engagement gate called by observation, fire control, and metrics."""
    if isinstance(track_state, dict):
        track_pos = np.asarray(track_state["pos"], dtype=np.float64)
        track_id = int(track_state.get("track_id", -1))
        confirmed = bool(track_state.get("confirmed", True))
        authorized = bool(track_state.get("authorized", True))
    elif hasattr(track_state, "pos"):
        track_pos = np.asarray(track_state.pos, dtype=np.float64)
        track_id = int(getattr(track_state, "track_id", -1))
        confirmed = bool(getattr(track_state, "confirmed", True))
        authorized = bool(getattr(track_state, "authorized", True))
    else:
        track_pos = np.asarray(track_state, dtype=np.float64)
        track_id = -1
        confirmed = True
        authorized = True

    diff = track_pos - np.asarray(effector_state.pos, dtype=np.float64)
    range_m = float(np.linalg.norm(diff))

    wcs = (
        defense_order.wcs_shorad
        if effector_state.kind.upper() == "SHORAD"
        else defense_order.wcs_interceptor
    )
    if wcs == WcsMode.WEAPONS_HOLD:
        return GateResult(ok=False, reason="wcs_hold", range_m=range_m)
    if not confirmed:
        return GateResult(ok=False, reason="unconfirmed", range_m=range_m)
    if not authorized:
        return GateResult(ok=False, reason="unauthorized", range_m=range_m)
    if effector_state.ammo <= 0:
        return GateResult(ok=False, reason="no_ammo", range_m=range_m)
    if effector_state.cooldown_s > 0.0:
        return GateResult(ok=False, reason="cooldown", range_m=range_m)
    if range_m < effector_state.r_min_m or range_m > effector_state.r_max_m:
        return GateResult(ok=False, reason="out_of_range", range_m=range_m)

    alt_m = float(track_pos[2])
    if alt_m < effector_state.alt_min_m or alt_m > effector_state.alt_max_m:
        return GateResult(ok=False, reason="out_of_altitude_band", range_m=range_m)

    if track_id >= 0:
        in_flight = effector_state.in_flight_by_track.get(track_id, 0)
        if in_flight >= defense_order.salvo_cap:
            return GateResult(ok=False, reason="salvo_cap", range_m=range_m)

    if (
        terrain is not None
        and hasattr(terrain, "visible")
        and not bool(terrain.visible(effector_state.slot, track_pos[0], track_pos[1], track_pos[2]))
    ):
        return GateResult(ok=False, reason="occluded", range_m=range_m)

    return GateResult(ok=True, reason="ok", range_m=range_m)
