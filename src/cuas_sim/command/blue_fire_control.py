"""Automated Blue layered fire control under standing orders (SPEC §6.1).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.picture import EffectorView, LaunchOrder, TacticalPicture
from cuas_sim.command.schemas import BlueDefenseOrder, WcsMode
from cuas_sim.systems.guidance import can_engage


@dataclass
class BlueCommandState:
    """Mutable per-episode Blue C2 standing-order overrides from executed NegationOrders.

    Truth-isolated: holds only Blue C2 posture overrides, never ground truth.
    """

    wcs_interceptor_override: WcsMode | None = None
    wcs_shorad_override: WcsMode | None = None
    site_wcs_override: dict[int, WcsMode] = field(default_factory=dict)
    engage_hold_until_t: float | None = None
    site_engage_hold_until_t: dict[int, float] = field(default_factory=dict)
    radar_emcon_slots: set[int] = field(default_factory=set)
    jammer_azimuth_overrides: dict[int, float] = field(default_factory=dict)
    salvo_cap_override: int | None = None
    decoy_rcs_threshold_override: float | None = None
    reserve_wave_released: bool = False
    abort_mission: bool = False
    executed_orders: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        """Reset all standing-order overrides to baseline."""
        self.wcs_interceptor_override = None
        self.wcs_shorad_override = None
        self.site_wcs_override.clear()
        self.engage_hold_until_t = None
        self.site_engage_hold_until_t.clear()
        self.radar_emcon_slots.clear()
        self.jammer_azimuth_overrides.clear()
        self.salvo_cap_override = None
        self.decoy_rcs_threshold_override = None
        self.reserve_wave_released = False
        self.abort_mission = False
        self.executed_orders.clear()

    def is_hold_active(self, t: float, effector_slot: int | None = None) -> bool:
        """Return True if global or site-level ENGAGE_HOLD / ABORT_MISSION is active at t."""
        if self.abort_mission:
            return True
        if self.engage_hold_until_t is not None and float(t) < float(self.engage_hold_until_t):
            return True
        if effector_slot is not None:
            until = self.site_engage_hold_until_t.get(int(effector_slot))
            if until is not None and float(t) < float(until):
                return True
        return False

    def effective_defense_order(
        self,
        base: BlueDefenseOrder,
        t: float,
        *,
        effector_slot: int | None = None,
        effector_kind: str | None = None,
    ) -> BlueDefenseOrder:
        """Build effective BlueDefenseOrder incorporating active CommandByNegation overrides."""
        updates: dict[str, Any] = {}
        if self.abort_mission:
            updates["wcs_interceptor"] = WcsMode.WEAPONS_HOLD
            updates["wcs_shorad"] = WcsMode.WEAPONS_HOLD
        else:
            if self.wcs_interceptor_override is not None:
                updates["wcs_interceptor"] = self.wcs_interceptor_override
            if self.wcs_shorad_override is not None:
                updates["wcs_shorad"] = self.wcs_shorad_override
            if effector_slot is not None and int(effector_slot) in self.site_wcs_override:
                swcs = self.site_wcs_override[int(effector_slot)]
                if effector_kind is not None and effector_kind.upper() == "SHORAD":
                    updates["wcs_shorad"] = swcs
                else:
                    updates["wcs_interceptor"] = swcs
            if self.engage_hold_until_t is not None and float(t) < float(self.engage_hold_until_t):
                updates["wcs_interceptor"] = WcsMode.WEAPONS_HOLD
                updates["wcs_shorad"] = WcsMode.WEAPONS_HOLD
            elif effector_slot is not None:
                until = self.site_engage_hold_until_t.get(int(effector_slot))
                if until is not None and float(t) < float(until):
                    if effector_kind is not None and effector_kind.upper() == "SHORAD":
                        updates["wcs_shorad"] = WcsMode.WEAPONS_HOLD
                    else:
                        updates["wcs_interceptor"] = WcsMode.WEAPONS_HOLD

        if self.salvo_cap_override is not None:
            updates["salvo_cap"] = max(1, int(self.salvo_cap_override))
        if self.decoy_rcs_threshold_override is not None:
            updates["decoy_rcs_threshold_m2"] = max(0.0, float(self.decoy_rcs_threshold_override))

        if not updates:
            return base
        return base.model_copy(update=updates)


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
    command_state: BlueCommandState | None = None,
) -> list[LaunchOrder]:
    """Assign effectors to confirmed, authorized tracks using DAL-weighted threat scoring.

    Reads strictly from ``picture`` (the double-buffered ``TacticalPicture``), calls
    ``can_engage(...)`` identically to observation builders, enforces ``salvo_cap``
    and ``shoot_look_shoot``, and honors active ``command_state`` standing-order overrides.
    """
    n_tracks = int(picture.track_id.shape[0])
    if n_tracks == 0 or not effectors:
        return []

    if command_state is not None:
        if command_state.abort_mission:
            return []
        if command_state.engage_hold_until_t is not None and float(t) < float(
            command_state.engage_hold_until_t
        ):
            return []
        eff_order_base = command_state.effective_defense_order(defense_order, t)
        has_site_wcs = bool(command_state.site_wcs_override)
    else:
        eff_order_base = defense_order
        has_site_wcs = False

    if (
        not has_site_wcs
        and eff_order_base.wcs_interceptor == WcsMode.WEAPONS_HOLD
        and eff_order_base.wcs_shorad == WcsMode.WEAPONS_HOLD
    ):
        return []

    ready_exist = any(
        eff.ammo > 0
        and eff.cooldown_s <= 0.0
        and (command_state is None or not command_state.is_hold_active(t, eff.slot))
        for eff in effectors
    )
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
        if eff_order_base.shoot_look_shoot and active_on_track >= 1:
            continue
        if active_on_track >= eff_order_base.salvo_cap:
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
            if command_state is not None and command_state.is_hold_active(t, eff.slot):
                continue
            eff_order = (
                command_state.effective_defense_order(
                    defense_order,
                    t,
                    effector_slot=eff.slot,
                    effector_kind=eff.kind,
                )
                if command_state is not None
                and (has_site_wcs or eff.slot in command_state.site_engage_hold_until_t)
                else eff_order_base
            )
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
                eff_order,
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
    "BlueCommandState",
    "BlueDefenseOrder",
    "EffectorView",
    "LaunchOrder",
    "TacticalPicture",
    "can_engage",
    "decide_fire_control",
    "threat_score_track",
]
