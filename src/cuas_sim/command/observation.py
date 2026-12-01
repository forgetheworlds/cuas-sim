"""Truth-isolated fixed-width observation builders for policies and RL (SPEC §2.3, §4).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.picture import EffectorView, GateResult, OwnshipObs, TacticalPicture
from cuas_sim.command.schemas import BlueDefenseOrder
from cuas_sim.systems.guidance import can_engage


@dataclass(frozen=True)
class IntelTarget:
    """Noisy pre-mission intelligence estimate of a Blue defended site."""

    name: str
    pos_enu: NDArray[np.float64]
    dal_weight: float


def build_ownship_obs(
    slots: NDArray[np.int32] | Sequence[int],
    nav_pos: NDArray[np.float64],
    nav_vel: NDArray[np.float64],
    energy: NDArray[np.float32],
    rwr_state: NDArray[np.int8],
    rwr_bearing_rad: NDArray[np.float32],
    comms_linked: NDArray[np.bool_],
    t: float,
    *,
    pad_width: int | None = None,
    terrain: Any = None,
    role: NDArray[np.int8] | None = None,
) -> OwnshipObs:
    """Build a truth-isolated (optionally fixed-width padded) OwnshipObs from nav_state.

    Reads strictly from ownship navigation estimate (``nav_pos``, ``nav_vel``) and receiver
    arrays, never ground-truth ``pos`` or ``vel``. Padded rows carry ``slots[i] == -1``.
    """
    slot_arr = np.asarray(slots, dtype=np.int32)
    n = int(slot_arr.shape[0])
    width = n if pad_width is None else max(n, int(pad_width))

    out_slots = np.full(width, -1, dtype=np.int32)
    out_pos = np.zeros((width, 3), dtype=np.float64)
    out_vel = np.zeros((width, 3), dtype=np.float64)
    out_energy = np.zeros(width, dtype=np.float32)
    out_rwr = np.zeros(width, dtype=np.int8)
    out_bearing = np.zeros(width, dtype=np.float32)
    out_comms = np.zeros(width, dtype=np.bool_)

    out_role = np.full(width, -1, dtype=np.int8) if role is not None else None
    out_agl = out_ahead = None
    if terrain is not None:
        out_agl = np.zeros(width, dtype=np.float32)
        out_ahead = np.zeros((width, 2), dtype=np.float32)

    if n > 0:
        out_slots[:n] = slot_arr
        out_pos[:n] = nav_pos[slot_arr]
        out_vel[:n] = nav_vel[slot_arr]
        out_energy[:n] = energy[slot_arr]
        out_rwr[:n] = rwr_state[slot_arr]
        out_bearing[:n] = rwr_bearing_rad[slot_arr]
        out_comms[:n] = comms_linked[slot_arr]
        if out_role is not None and role is not None:
            out_role[:n] = np.asarray(role)[slot_arr]
        if out_agl is not None and out_ahead is not None:
            for i in range(n):
                x, y, z = (float(v) for v in out_pos[i])
                vx, vy = float(out_vel[i, 0]), float(out_vel[i, 1])
                h = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
                c, sn = math.cos(h), math.sin(h)
                out_agl[i] = z - float(terrain.elevation(x, y))
                for j, d in enumerate((150.0, 350.0)):
                    out_ahead[i, j] = float(terrain.elevation(x + d * c, y + d * sn)) - z

    return OwnshipObs(
        slots=out_slots,
        nav_pos=out_pos,
        nav_vel=out_vel,
        energy=out_energy,
        rwr_state=out_rwr,
        rwr_bearing_rad=out_bearing,
        comms_linked=out_comms,
        t=float(t),
        agl_m=out_agl,
        terrain_ahead_m=out_ahead,
        role=out_role,
    )


def build_padded_track_table(
    picture: TacticalPicture,
    t: float,
    max_tracks: int = 32,
) -> dict[str, NDArray[Any]]:
    """Build a fixed-width padded perception track table from ``TacticalPicture``."""
    width = int(max_tracks)
    track_id = np.full(width, -1, dtype=np.int32)
    pos = np.zeros((width, 3), dtype=np.float64)
    vel = np.zeros((width, 3), dtype=np.float64)
    confirmed = np.zeros(width, dtype=np.bool_)
    authorized = np.zeros(width, dtype=np.bool_)
    est_rcs_m2 = np.zeros(width, dtype=np.float64)
    confidence = np.zeros(width, dtype=np.float64)
    is_decoy = np.zeros(width, dtype=np.bool_)
    valid_mask = np.zeros(width, dtype=np.bool_)

    n_src = int(picture.track_id.shape[0])
    if n_src > 0 and width > 0:
        pos_ext, vel_ext = picture.extrapolate(t)
        n = min(n_src, width)
        track_id[:n] = picture.track_id[:n]
        pos[:n] = pos_ext[:n]
        vel[:n] = vel_ext[:n]
        confirmed[:n] = picture.confirmed[:n]
        t_auth = picture.t_authorized[:n]
        authorized[:n] = np.isfinite(t_auth) & (float(t) >= t_auth)
        if picture.est_rcs_m2 is not None:
            est_rcs_m2[:n] = picture.est_rcs_m2[:n]
        if picture.confidence is not None:
            confidence[:n] = picture.confidence[:n]
        else:
            confidence[:n] = 1.0
        if picture.is_decoy is not None:
            is_decoy[:n] = picture.is_decoy[:n]
        valid_mask[:n] = True

    return {
        "track_id": track_id,
        "pos": pos,
        "vel": vel,
        "confirmed": confirmed,
        "authorized": authorized,
        "est_rcs_m2": est_rcs_m2,
        "confidence": confidence,
        "is_decoy": is_decoy,
        "valid_mask": valid_mask,
    }


def build_effector_view(
    *,
    slot: int,
    kind: str,
    pos: NDArray[np.float64] | Sequence[float],
    ammo: int,
    cooldown_s: float,
    r_min_m: float,
    r_max_m: float,
    alt_min_m: float,
    alt_max_m: float,
    in_flight_by_track: dict[int, int] | None = None,
) -> EffectorView:
    """Construct a truth-isolated ``EffectorView`` for ``can_engage`` & fire control."""
    return EffectorView(
        slot=int(slot),
        kind=str(kind),
        pos=np.asarray(pos, dtype=np.float64).copy(),
        ammo=int(ammo),
        cooldown_s=float(cooldown_s),
        r_min_m=float(r_min_m),
        r_max_m=float(r_max_m),
        alt_min_m=float(alt_min_m),
        alt_max_m=float(alt_max_m),
        in_flight_by_track={} if in_flight_by_track is None else dict(in_flight_by_track),
    )


def eval_effector_gates(
    effectors: Sequence[EffectorView],
    picture: TacticalPicture,
    defense_order: BlueDefenseOrder,
    t: float,
    *,
    terrain: Any = None,
    viewsheds: Any = None,
) -> dict[tuple[int, int], GateResult]:
    """Evaluate unified ``can_engage(...)`` across all (effector, track) pairs."""
    results: dict[tuple[int, int], GateResult] = {}
    n_tracks = int(picture.track_id.shape[0])
    if n_tracks == 0 or not effectors:
        return results

    pos_ext, _ = picture.extrapolate(t)
    grids = getattr(viewsheds, "grids", None)
    for i in range(n_tracks):
        tid = int(picture.track_id[i])
        t_pos = pos_ext[i]
        t_auth = float(picture.t_authorized[i])
        est_rcs = float(picture.est_rcs_m2[i]) if picture.est_rcs_m2 is not None else None
        conf = float(picture.confidence[i]) if picture.confidence is not None else 1.0
        decoy = bool(picture.is_decoy[i]) if picture.is_decoy is not None else False
        track_dict = {
            "track_id": tid,
            "pos": t_pos,
            "confirmed": bool(picture.confirmed[i]),
            "t_authorized": t_auth,
            "authorized": bool(math.isfinite(t_auth) and float(t) >= t_auth),
            "t": float(t),
            "is_decoy": decoy,
            "est_rcs_m2": est_rcs,
            "confidence": conf,
        }
        for eff in effectors:
            vis: bool | None = None
            if viewsheds is not None and (grids is None or eff.slot in grids):
                vis = bool(
                    viewsheds.visible(eff.slot, float(t_pos[0]), float(t_pos[1]), float(t_pos[2]))
                )
            results[(eff.slot, tid)] = can_engage(
                eff,
                track_dict,
                defense_order,
                terrain=terrain,
                viewshed_visible=vis,
            )
    return results


__all__ = [
    "EffectorView",
    "GateResult",
    "IntelTarget",
    "OwnshipObs",
    "TacticalPicture",
    "build_effector_view",
    "build_ownship_obs",
    "build_padded_track_table",
    "can_engage",
    "eval_effector_gates",
]
