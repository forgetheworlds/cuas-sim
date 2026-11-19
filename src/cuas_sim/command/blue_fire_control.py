"""Automated Blue layered fire control under standing orders (SPEC §6.1).

TRUTH ISOLATION: this module must NEVER import cuas_sim.core.state (enforced by import-linter).
It receives only plain dicts / numpy arrays describing effector status and the buffered
perceived tactical picture.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cuas_sim.core.enums import WCS, Mode
from cuas_sim.systems.guidance import GateResult, can_engage, pronav_accel


@dataclass
class LaunchCommand:
    launcher_id: int
    interceptor_slot: int
    track_slot: int
    aim_pos: np.ndarray
    aim_vel: np.ndarray


@dataclass
class FireControlState:
    assigned: dict[int, int] = field(default_factory=dict)  # track_slot -> interceptor_slot
    pending_launches: list[LaunchCommand] = field(default_factory=list)

    def reset(self) -> None:
        self.assigned.clear()
        self.pending_launches.clear()


def _effector_dict(alive, ammo, cooldown, mode, energy, pos, viewshed=None) -> dict:
    return {
        "alive": bool(alive),
        "ammo": int(ammo),
        "cooldown_s": float(cooldown),
        "mode": int(mode),
        "energy": float(energy),
        "pos": np.asarray(pos),
        "viewshed": viewshed,
        "require_launch": False,
    }


def _track_dict(confirmed, authorized, pos, vel, is_false, effector_pos) -> dict:
    r = float(np.linalg.norm(np.asarray(pos) - np.asarray(effector_pos)))
    closing = True
    return {
        "confirmed": bool(confirmed),
        "authorized": bool(authorized),
        "pos": np.asarray(pos),
        "vel": np.asarray(vel),
        "range_m": r,
        "closing": closing,
        "is_false": bool(is_false),
    }


def step_fire_control(
    t: float,
    defense_order: dict,
    launchers: list[dict],
    magazine: list[dict],
    tracks: list[dict],
    fc: FireControlState,
    N_prime: float = 4.0,
) -> tuple[list[LaunchCommand], dict[int, np.ndarray]]:
    """Return (new launches, interceptor_slot -> cmd_accel).

    ``launchers``: [{id, alive, ammo, cooldown_s, mode, energy, pos, viewshed}]
    ``magazine``:  [{slot, alive, mode, launcher_id}]  (STOWED interceptors)
    ``tracks``:    [{slot, confirmed, authorized, pos, vel, is_false}]
    """
    cmd_acc: dict[int, np.ndarray] = {}
    new_launches: list[LaunchCommand] = []
    order = {
        "wcs": int(defense_order.get("wcs", WCS.WEAPONS_FREE)),
        "min_range_m": float(defense_order.get("min_engage_range_m", 200.0)),
        "max_range_m": float(defense_order.get("max_engage_range_m", 6000.0)),
        "allow_false_tracks": bool(defense_order.get("allow_false_tracks", False)),
    }
    max_salvo = int(defense_order.get("max_salvo", 2))
    # strict: an interceptor (and its launcher's cooldown) is consumed by the first launch in a tick
    # (M5-scale calibrated runs; the legacy path could assign one rail to two tracks in the same tick).
    strict = bool(defense_order.get("strict_rails", False))
    used_slots: set[int] = set()
    used_launchers: set[int] = set()
    # Drop assignments to dead interceptors
    for trk, ix in list(fc.assigned.items()):
        if not any(m["slot"] == ix and m["alive"] and m["mode"] != Mode.STOWED for m in magazine):
            # still flying?
            alive_ix = [m for m in magazine if m["slot"] == ix and m["alive"]]
            if not alive_ix:
                del fc.assigned[trk]

    # Guide already-assigned interceptors
    track_by_slot = {tr["slot"]: tr for tr in tracks}
    for trk_slot, ix_slot in fc.assigned.items():
        tr = track_by_slot.get(trk_slot)
        if tr is None:
            continue
        # Find interceptor pose from magazine entry's live state fields if present
        ix = next((m for m in magazine if m["slot"] == ix_slot), None)
        if ix is None or not ix.get("alive"):
            continue
        if "pos" in ix and "vel" in ix:
            cmd_acc[ix_slot] = pronav_accel(ix["pos"], ix["vel"], tr["pos"], tr["vel"], N_prime)

    # Consider new launches
    launched_this_tick = 0
    for tr in sorted(tracks, key=lambda t: float(np.linalg.norm(t["pos"][:2])), reverse=False):
        if tr["slot"] in fc.assigned:
            continue
        if launched_this_tick >= max_salvo:
            break
        for launcher in launchers:
            if launcher["ammo"] <= 0 or launcher["cooldown_s"] > 0 or not launcher["alive"]:
                continue
            if strict and launcher["id"] in used_launchers:
                continue
            gate: GateResult = can_engage(
                _effector_dict(
                    launcher["alive"],
                    launcher["ammo"],
                    launcher["cooldown_s"],
                    launcher["mode"],
                    launcher["energy"],
                    launcher["pos"],
                    launcher.get("viewshed"),
                ),
                _track_dict(
                    tr["confirmed"],
                    tr["authorized"],
                    tr["pos"],
                    tr["vel"],
                    tr.get("is_false", False),
                    launcher["pos"],
                ),
                order,
            )
            if not gate.ok:
                continue
            # Find a STOWED interceptor on this launcher
            stowed = [
                m
                for m in magazine
                if m["mode"] == Mode.STOWED and m["alive"] and m["launcher_id"] == launcher["id"]
                and not (strict and m["slot"] in used_slots)
            ]
            if not stowed:
                continue
            m = stowed[0]
            cmd = LaunchCommand(
                launcher_id=launcher["id"],
                interceptor_slot=m["slot"],
                track_slot=tr["slot"],
                aim_pos=np.asarray(tr["pos"], float).copy(),
                aim_vel=np.asarray(tr["vel"], float).copy(),
            )
            new_launches.append(cmd)
            fc.assigned[tr["slot"]] = m["slot"]
            fc.pending_launches.append(cmd)
            launched_this_tick += 1
            used_slots.add(m["slot"])
            used_launchers.add(launcher["id"])
            break
    return new_launches, cmd_acc
