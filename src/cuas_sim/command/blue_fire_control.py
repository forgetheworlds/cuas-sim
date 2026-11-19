"""Automated Blue layered fire control under standing orders (SPEC §6.1).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.picture import EffectorView, LaunchOrder, TacticalPicture
from cuas_sim.command.schemas import BlueDefenseOrder, WcsMode
from cuas_sim.systems.guidance import can_engage


def threat_score_track(
    track_pos: NDArray[np.float64],
    track_vel: NDArray[np.float64],
    dal_sites: Sequence[tuple[float, float, float]],
) -> float:
    """Compute DAL-weighted time-to-go threat urgency score (higher = higher priority)."""
    if not dal_sites:
        return 1.0

    tx, ty = float(track_pos[0]), float(track_pos[1])
    vx, vy = float(track_vel[0]), float(track_vel[1])

    max_weighted = 0.0
    sum_weighted = 0.0
    min_dist = float("inf")
    has_dal = False

    for sx, sy, w in dal_sites:
        dx = float(sx) - tx
        dy = float(sy) - ty
        dist = math.hypot(dx, dy)
        if dist < min_dist:
            min_dist = dist
        if w <= 0.0:
            continue
        has_dal = True
        inv_d = 1.0 / max(dist, 1.0)
        v_close = max(10.0, (vx * dx + vy * dy) * inv_d)
        t_go = max(0.5, dist / v_close)
        score_s = float(w) / t_go
        if score_s > max_weighted:
            max_weighted = score_s
        sum_weighted += score_s

    if has_dal:
        return max_weighted + 0.1 * sum_weighted
    return 1.0 / max(min_dist, 1.0)


def decide_fire_control(
    picture: TacticalPicture,
    effectors: Sequence[EffectorView],
    defense_order: BlueDefenseOrder,
    t: float,
    *,
    terrain: Any = None,
    viewsheds: Any = None,
    dal_sites: Sequence[tuple[float, float, float]] = (),
) -> list[LaunchOrder]:
    """Assign effectors to confirmed, authorized tracks using DAL-weighted threat scoring.

    Reads strictly from ``picture`` (the double-buffered ``TacticalPicture``), calls
    ``can_engage(...)`` identically to observation builders, and enforces ``salvo_cap``
    and ``shoot_look_shoot`` across the tick.
    """
    n_tracks = int(picture.track_id.shape[0])
    if n_tracks == 0 or not effectors:
        return []

    if (
        defense_order.wcs_interceptor == WcsMode.WEAPONS_HOLD
        and defense_order.wcs_shorad == WcsMode.WEAPONS_HOLD
    ):
        return []

    ready_exist = any(eff.ammo > 0 and eff.cooldown_s <= 0.0 for eff in effectors)
    if not ready_exist:
        return []

    pos_ext, vel_ext = picture.extrapolate(t)

    # Filter confirmed & C2-authorized tracks and score by DAL-weighted time-to-go
    candidates: list[tuple[float, int, int]] = []
    for i in range(n_tracks):
        if not bool(picture.confirmed[i]):
            continue
        t_auth = float(picture.t_authorized[i])
        if not math.isfinite(t_auth) or float(t) < t_auth:
            continue
        tid = int(picture.track_id[i])
        score = threat_score_track(pos_ext[i], vel_ext[i], dal_sites)
        candidates.append((-score, tid, i))

    if not candidates:
        return []

    candidates.sort()

    # Mutable per-tick effector views so multiple tracks on one tick respect ammo/cooldown/salvo
    work_ammo: dict[int, int] = {eff.slot: int(eff.ammo) for eff in effectors}
    work_cooldown: dict[int, float] = {eff.slot: float(eff.cooldown_s) for eff in effectors}
    work_in_flight: dict[int, dict[int, int]] = {
        eff.slot: dict(eff.in_flight_by_track) for eff in effectors
    }

    # Global in-flight count per track across all effectors
    global_in_flight: dict[int, int] = {}
    for eff in effectors:
        for tid_k, cnt in eff.in_flight_by_track.items():
            global_in_flight[tid_k] = global_in_flight.get(tid_k, 0) + int(cnt)

    grids = getattr(viewsheds, "grids", None)
    orders: list[LaunchOrder] = []

    for _, tid, idx in candidates:
        active_on_track = global_in_flight.get(tid, 0)
        if defense_order.shoot_look_shoot and active_on_track >= 1:
            continue
        if active_on_track >= defense_order.salvo_cap:
            continue

        t_pos = pos_ext[idx]
        t_auth = float(picture.t_authorized[idx])
        est_rcs = float(picture.est_rcs_m2[idx]) if picture.est_rcs_m2 is not None else None
        conf = float(picture.confidence[idx]) if picture.confidence is not None else 1.0
        decoy = bool(picture.is_decoy[idx]) if picture.is_decoy is not None else False
        track_dict = {
            "track_id": tid,
            "pos": t_pos,
            "confirmed": True,
            "t_authorized": t_auth,
            "authorized": True,
            "t": float(t),
            "is_decoy": decoy,
            "est_rcs_m2": est_rcs,
            "confidence": conf,
        }

        best_eff: EffectorView | None = None
        best_range = float("inf")

        for eff in effectors:
            eff_work = EffectorView(
                slot=eff.slot,
                kind=eff.kind,
                pos=eff.pos,
                ammo=work_ammo[eff.slot],
                cooldown_s=work_cooldown[eff.slot],
                r_min_m=eff.r_min_m,
                r_max_m=eff.r_max_m,
                alt_min_m=eff.alt_min_m,
                alt_max_m=eff.alt_max_m,
                in_flight_by_track=work_in_flight[eff.slot],
            )
            vis: bool | None = None
            if viewsheds is not None and (grids is None or eff.slot in grids):
                vis = bool(
                    viewsheds.visible(eff.slot, float(t_pos[0]), float(t_pos[1]), float(t_pos[2]))
                )
            gate = can_engage(
                eff_work,
                track_dict,
                defense_order,
                terrain=terrain,
                viewshed_visible=vis,
            )
            if gate.ok and gate.range_m < best_range:
                best_range = gate.range_m
                best_eff = eff

        if best_eff is not None:
            orders.append(LaunchOrder(effector_slot=best_eff.slot, track_id=tid))
            work_ammo[best_eff.slot] -= 1
            work_cooldown[best_eff.slot] = max(work_cooldown[best_eff.slot], 1.0)
            work_in_flight[best_eff.slot][tid] = work_in_flight[best_eff.slot].get(tid, 0) + 1
            global_in_flight[tid] = active_on_track + 1

    return orders


__all__ = [
    "BlueDefenseOrder",
    "EffectorView",
    "LaunchOrder",
    "TacticalPicture",
    "can_engage",
    "decide_fire_control",
    "threat_score_track",
]
