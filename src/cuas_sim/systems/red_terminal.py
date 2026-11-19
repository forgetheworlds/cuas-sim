"""Red strike EO/IR terminal seeker + terminal-dive guidance (SPEC §1.4 "Red EO/IR CEP", §5.4).

Midcourse, Red strike policies fly on their (possibly GNSS-drifted) nav estimate toward an
*intel* aim point (``policy.aim_xy``) that carries pre-mission siting error.  Terminal attack is
handled here as an engine-side payload model, symmetric to Blue's interceptor seeker:

* Acquisition: an alive, armed STRIKE platform acquires a Defended-Asset-List (DAL) ground target
  when it is inside ``acq_range_m`` slant range, inside the forward search FOV about its ground
  track, has terrain line-of-sight, and the target lies within ``intel_gate_m`` of the intel aim
  point (the seeker searches a basket around where intel says the target is).
* Lock: on acquisition a fixed aimpoint error (EO/IR CEP, Gaussian ``aim_sigma_m`` per horizontal
  axis) is drawn from the ``red_terminal`` RNG stream.  Guidance is on the *relative* EO
  measurement, so GNSS drift does not bias terminal homing (it only biases midcourse ingress
  and therefore whether acquisition ever happens).
* Terminal dive: heading to the aimpoint and a geometric flight-path command
  ``gamma = atan2(dz, d_xy)``; airframe dive limits are enforced by the platform model, so a
  fixed-wing that acquires too close/high overshoots and must re-attack (realistic failure).

The module also emits the ``TERMINAL_ENVELOPE`` event (first time an alive strike is within
``envelope_m`` horizontal of a DAL asset), which defines a leaker/penetration (SPEC §6.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cuas_sim.core.enums import AltMode, Role, Team
from cuas_sim.platforms.intent import Intent


@dataclass
class RedTerminalParams:
    acq_range_m: float = 900.0
    fov_half_rad: float = float(np.deg2rad(60.0))
    aim_sigma_m: float = 2.5
    intel_gate_m: float = 1000.0
    envelope_m: float = 200.0
    los_samples: int = 12
    min_terminal_speed_mps: float = 25.0


def terrain_los(terrain, a: np.ndarray, b: np.ndarray, n: int = 12, clearance_m: float = 2.0) -> bool:
    """Sampled straight-line terrain LOS between two ENU points (endpoints excluded)."""
    s = np.linspace(0.0, 1.0, n + 2)[1:-1]
    pts = a[None, :] + (b - a)[None, :] * s[:, None]
    zt = np.asarray(terrain.elevation(pts[:, 0], pts[:, 1]), float)
    return bool(np.all(pts[:, 2] > zt + clearance_m))


class RedTerminalSeeker:
    def __init__(self, params: RedTerminalParams | None = None):
        self.p = params or RedTerminalParams()
        self.lock: dict[int, tuple[int, np.ndarray]] = {}
        self.enveloped: set[int] = set()
        self.committed: set[int] = set()

    def reset(self) -> None:
        self.lock.clear()
        self.enveloped.clear()
        self.committed.clear()

    def step(self, st, policies: dict, terrain, rng, events: list[dict]) -> dict[int, Intent]:
        p = self.p
        dal = np.flatnonzero(st.allocated & st.alive & (st.team == Team.BLUE) & (st.dal_weight > 0))
        out: dict[int, Intent] = {}
        if dal.size == 0:
            return out
        strikes = np.flatnonzero(
            st.allocated & st.alive & (st.team == Team.RED) & (st.role == Role.STRIKE) & (st.warhead_mass_kg > 0)
        )
        for eid in strikes:
            eid = int(eid)
            pos = st.pos[eid]
            # --- envelope bookkeeping (truth geometry; scoring only) ---
            if eid not in self.enveloped:
                dxy_all = np.linalg.norm(st.pos[dal, :2] - pos[:2], axis=1)
                j = int(np.argmin(dxy_all))
                if dxy_all[j] <= p.envelope_m:
                    self.enveloped.add(eid)
                    events.append(
                        {"t": float(st.t), "type": "TERMINAL_ENVELOPE", "entity_id": eid,
                         "asset_id": int(dal[j]), "range_xy_m": float(dxy_all[j])}
                    )
            # --- acquisition ---
            lk = self.lock.get(eid)
            if lk is not None and not st.alive[lk[0]]:
                self.lock.pop(eid)
                lk = None
            if lk is None:
                pol = policies.get(eid)
                aim = getattr(pol, "aim_xy", None)
                vel = st.vel[eid]
                sp_xy = float(np.linalg.norm(vel[:2]))
                best, best_d = None, 1e18
                for ai in dal:
                    rel = st.pos[ai] - pos
                    R = float(np.linalg.norm(rel))
                    if R > p.acq_range_m:
                        continue
                    if aim is not None:
                        if float(np.hypot(st.pos[ai, 0] - aim[0], st.pos[ai, 1] - aim[1])) > p.intel_gate_m:
                            continue
                    if sp_xy > 1.0:
                        cosang = float(np.dot(rel[:2], vel[:2]) / (max(np.linalg.norm(rel[:2]), 1e-6) * sp_xy))
                        if cosang < np.cos(p.fov_half_rad):
                            continue
                    if not terrain_los(terrain, pos, st.pos[ai] + np.array([0.0, 0.0, 3.0]), p.los_samples):
                        continue
                    # Prefer the asset closest to the intel aim point (else nearest)
                    d = (float(np.hypot(st.pos[ai, 0] - aim[0], st.pos[ai, 1] - aim[1]))
                         if aim is not None else R)
                    if d < best_d:
                        best, best_d = int(ai), d
                if best is None:
                    continue
                off = rng.normal(0.0, p.aim_sigma_m, 2)
                lk = (best, off)
                self.lock[eid] = lk
                events.append({"t": float(st.t), "type": "RED_TERMINAL_LOCK", "entity_id": eid,
                               "asset_id": best, "range_m": float(np.linalg.norm(st.pos[best] - pos))})
            ai, off = lk
            tgt = st.pos[ai].copy()
            tgt[:2] += off
            tgt[2] += 1.0
            rel = tgt - pos
            dxy = float(np.linalg.norm(rel[:2]))
            hdg = float(np.arctan2(rel[1], rel[0])) if dxy > 0.5 else float(st.rpy[eid, 2])
            gamma = float(np.arctan2(rel[2], max(dxy, 1.0)))
            spd = max(float(st.speed[eid]), p.min_terminal_speed_mps)
            pol = policies.get(eid)
            spd = max(spd, float(getattr(pol, "speed", spd) or spd))
            commit = float(getattr(pol, "dive_commit_rad", 0.0) or 0.0)
            if eid not in self.committed and -gamma < commit:
                # Locked but not yet at the commit depression angle: run in level toward target
                out[eid] = Intent(hdg, float(pos[2]), int(AltMode.ASL), spd, "cruise")
                continue
            if eid not in self.committed:
                self.committed.add(eid)
                events.append({"t": float(st.t), "type": "TERMINAL_DIVE", "entity_id": eid,
                               "asset_id": int(ai), "gamma_rad": gamma})
            out[eid] = Intent(hdg, float(tgt[2]), int(AltMode.ASL), spd, "dive", gamma)
        return out
