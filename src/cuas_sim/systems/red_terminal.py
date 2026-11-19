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
    # M5-scale: coordinate-guided OWA (GNSS/INS aimpoint, no seeker) commits on its *navigation* estimate once the
    # intel aim point is within this horizontal range; GNSS-denied INS drift therefore shifts the impact point.
    coord_lock_range_m: float = 3000.0
    # M5 passive defences: inside this slant range the EO/IR seeker can recognise a decoy (one Bernoulli trial
    # per
    # strike x decoy with P = decoy_recognition_p), drop the lock and re-acquire excluding it.
    decoy_recognition_range_m: float = 150.0
    decoy_recognition_p: float = 0.5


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
        self.enveloped_site: set[int] = set()
        self.rejected: dict[int, set[int]] = {}
        self._decoy_tested: set[tuple[int, int]] = set()
        self.installation = None  # M5: InstallationSystem; structures with DAL weight become lock candidates
        self.profiles = None  # M5-scale ProfileTable (coordinate-guided flag, per-profile aim sigma)

    def reset(self) -> None:
        self.lock.clear()
        self.enveloped.clear()
        self.committed.clear()
        self.enveloped_site.clear()
        self.rejected.clear()
        self._decoy_tested.clear()

    def _coord(self, eid: int) -> bool:
        P = self.profiles
        return bool(P is not None and P.coord[eid])

    def _sigma(self, eid: int) -> float:
        P = self.profiles
        return float(P.aim_sigma_m[eid]) if (P is not None and P.has[eid]) else self.p.aim_sigma_m

    def _coord_pick(self, st, eid: int, pts: np.ndarray, keys, aim) -> int | None:
        """Coordinate-guided lock: the DAL object nearest the intel aim point, once nav says we are close."""
        if aim is None or pts.shape[0] == 0:
            return None
        nav = st.nav_pos[eid]
        if float(np.hypot(nav[0] - aim[0], nav[1] - aim[1])) > self.p.coord_lock_range_m:
            return None
        d_aim = np.hypot(pts[:, 0] - aim[0], pts[:, 1] - aim[1])
        j = int(np.argmin(d_aim))
        if d_aim[j] > self.p.intel_gate_m:
            return None
        return int(keys[j])

    def step(self, st, policies: dict, terrain, rng, events: list[dict]) -> dict[int, Intent]:
        p = self.p
        dal = np.flatnonzero(st.allocated & st.alive & (st.team == Team.BLUE) & (st.dal_weight > 0))
        out: dict[int, Intent] = {}
        inst = self.installation
        if inst is not None:
            return self._step_with_installation(st, policies, terrain, rng, events, dal, inst)
        if dal.size == 0:
            return out
        strikes = np.flatnonzero(
            st.allocated
            & st.alive
            & (st.team == Team.RED)
            & (st.role == Role.STRIKE)
            & (st.warhead_mass_kg > 0)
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
                        {
                            "t": float(st.t),
                            "type": "TERMINAL_ENVELOPE",
                            "entity_id": eid,
                            "asset_id": int(dal[j]),
                            "range_xy_m": float(dxy_all[j]),
                        }
                    )
            # --- acquisition ---
            lk = self.lock.get(eid)
            if lk is not None and not st.alive[lk[0]] and not self._coord(eid):
                self.lock.pop(eid)
                lk = None
            if lk is None and self._coord(eid):
                best = self._coord_pick(st, eid, st.pos[dal], dal, getattr(policies.get(eid), "aim_xy", None))
                if best is None:
                    continue
                lk = (best, rng.normal(0.0, self._sigma(eid), 2))
                self.lock[eid] = lk
                events.append({"t": float(st.t), "type": "RED_TERMINAL_LOCK", "entity_id": eid, "asset_id": best,
                               "range_m": float(np.linalg.norm(st.pos[best] - pos)), "guidance": "coordinate"})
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
                        cosang = float(
                            np.dot(rel[:2], vel[:2]) / (max(np.linalg.norm(rel[:2]), 1e-6) * sp_xy)
                        )
                        if cosang < np.cos(p.fov_half_rad):
                            continue
                    if not terrain_los(terrain, pos, st.pos[ai] + np.array([0.0, 0.0, 3.0]), p.los_samples):
                        continue
                    # Prefer the asset closest to the intel aim point (else nearest)
                    d = (
                        float(np.hypot(st.pos[ai, 0] - aim[0], st.pos[ai, 1] - aim[1]))
                        if aim is not None
                        else R
                    )
                    if d < best_d:
                        best, best_d = int(ai), d
                if best is None:
                    continue
                off = rng.normal(0.0, self._sigma(eid), 2)
                lk = (best, off)
                self.lock[eid] = lk
                events.append(
                    {
                        "t": float(st.t),
                        "type": "RED_TERMINAL_LOCK",
                        "entity_id": eid,
                        "asset_id": best,
                        "range_m": float(np.linalg.norm(st.pos[best] - pos)),
                    }
                )
            ai, off = lk
            tgt = st.pos[ai].copy()
            tgt[:2] += off
            tgt[2] += 1.0
            rel = tgt - (st.nav_pos[eid] if self._coord(eid) else pos)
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
                events.append(
                    {
                        "t": float(st.t),
                        "type": "TERMINAL_DIVE",
                        "entity_id": eid,
                        "asset_id": int(ai),
                        "gamma_rad": gamma,
                    }
                )
            out[eid] = Intent(hdg, float(tgt[2]), int(AltMode.ASL), spd, "dive", gamma)
        return out

    # ------------------------------------------------------------------ M5: installation structures as
    # targets
    def _target_pos(self, st, inst, key: int) -> np.ndarray:
        """Lock key >= 0: WorldState slot; key < 0: installation structure -(key + 1) (roof-centre
        aimpoint)."""
        if key >= 0:
            return st.pos[key].copy()
        return inst.L.aim[-key - 1].copy()

    def _target_alive(self, st, inst, key: int) -> bool:
        return bool(st.alive[key]) if key >= 0 else bool(inst.alive[-key - 1])

    def _step_with_installation(self, st, policies, terrain, rng, events, dal, inst) -> dict[int, Intent]:
        """Same acquisition / dive logic as ``step`` with DAL structures added as candidates (vectorised)."""
        p = self.p
        out: dict[int, Intent] = {}
        Lay = inst.L
        sk = np.flatnonzero(inst.alive & ((Lay.weight > 0) | Lay.decoy))
        s_pts = inst.L.aim[sk] if sk.size else np.zeros((0, 3))
        keys = np.concatenate([dal.astype(int), -(sk.astype(int) + 1)])
        pts = np.vstack([st.pos[dal], s_pts]) if keys.size else np.zeros((0, 3))
        if keys.size == 0:
            return out
        # per-candidate EO/IR acquisition range: camouflaged structures are acquired only at CAMO_ACQ_FACTOR x
        # range
        from cuas_sim.terrain.installation import CAMO_ACQ_FACTOR

        acq = np.full(keys.size, p.acq_range_m)
        if sk.size:
            acq[dal.size :] = np.where(Lay.camo[sk], p.acq_range_m * CAMO_ACQ_FACTOR, p.acq_range_m)
        strikes = np.flatnonzero(
            st.allocated
            & st.alive
            & (st.team == Team.RED)
            & (st.role == Role.STRIKE)
            & (st.warhead_mass_kg > 0)
        )
        if self.profiles is not None and strikes.size and pts.shape[0]:
            # Broad phase (scale kernel): an unlocked strike farther than every acquisition / envelope / coordinate
            # lock radius from all DAL objects can neither lock nor enter the envelope this tick.
            P = self.profiles
            if np.any(P.has):
                dmin = np.min(np.sqrt(np.sum((st.pos[strikes][:, None, :2] - pts[None, :, :2]) ** 2, axis=2)), axis=1)
                r_eo = max(p.acq_range_m, p.envelope_m + inst.L.max_half_diag) + 10.0
                r_co = p.coord_lock_range_m + p.intel_gate_m + 1000.0
                rad = np.where(P.coord[strikes], max(r_co, r_eo), r_eo)
                locked = np.array([int(e) in self.lock for e in strikes], bool)
                strikes = strikes[locked | (dmin <= rad)]
        for eid in strikes:
            eid = int(eid)
            pos = st.pos[eid]
            dxy = None
            if eid not in self.enveloped_site and dal.size:
                # site-only envelope (comparable with a no-installation base): Blue static DAL slots only
                d_s = np.sqrt(np.sum((st.pos[dal, :2] - pos[:2]) ** 2, axis=1))
                js = int(np.argmin(d_s))
                if d_s[js] <= p.envelope_m:
                    self.enveloped_site.add(eid)
                    events.append(
                        {
                            "t": float(st.t),
                            "type": "TERMINAL_ENVELOPE_SITE",
                            "entity_id": eid,
                            "asset_id": int(dal[js]),
                            "range_xy_m": float(d_s[js]),
                        }
                    )
            if eid not in self.enveloped:
                # slots: horizontal range to the asset point; structures: to the footprint edge
                dxy = np.sqrt(np.sum((pts[:, :2] - pos[:2]) ** 2, axis=1))
                if sk.size and float(np.min(dxy[dal.size :])) <= p.envelope_m + inst.L.max_half_diag:
                    u, v = inst.L.to_local(np.array([pos[0]]), np.array([pos[1]]))
                    du = np.maximum(np.abs(u[0]) - inst.L.hl, 0.0)[sk]
                    dv = np.maximum(np.abs(v[0]) - inst.L.hw, 0.0)[sk]
                    dxy[dal.size :] = np.hypot(du, dv)
                j = int(np.argmin(dxy))
                if dxy[j] <= p.envelope_m:
                    self.enveloped.add(eid)
                    ev = {
                        "t": float(st.t),
                        "type": "TERMINAL_ENVELOPE",
                        "entity_id": eid,
                        "asset_id": int(keys[j]),
                        "range_xy_m": float(dxy[j]),
                    }
                    if keys[j] < 0:
                        ev["structure"] = inst.L.structures[-int(keys[j]) - 1].name
                    events.append(ev)
            lk = self.lock.get(eid)
            if lk is not None and not self._target_alive(st, inst, lk[0]) and not self._coord(eid):
                self.lock.pop(eid)
                lk = None
            if (
                lk is not None
                and lk[0] < 0
                and Lay.decoy[-lk[0] - 1]
                and (eid, lk[0]) not in self._decoy_tested
                and not self._coord(eid)
            ):
                k = -lk[0] - 1
                if float(np.linalg.norm(Lay.aim[k] - pos)) <= p.decoy_recognition_range_m:
                    self._decoy_tested.add((eid, lk[0]))
                    if rng.random() < p.decoy_recognition_p:
                        self.rejected.setdefault(eid, set()).add(int(lk[0]))
                        self.lock.pop(eid)
                        self.committed.discard(eid)
                        events.append(
                            {
                                "t": float(st.t),
                                "type": "RED_DECOY_REJECTED",
                                "entity_id": eid,
                                "structure": Lay.structures[k].name,
                            }
                        )
                        lk = None
            if lk is None and self._coord(eid):
                best = self._coord_pick(st, eid, pts, keys, getattr(policies.get(eid), "aim_xy", None))
                if best is None:
                    continue
                lk = (best, rng.normal(0.0, self._sigma(eid), 2))
                self.lock[eid] = lk
                ev = {"t": float(st.t), "type": "RED_TERMINAL_LOCK", "entity_id": eid, "asset_id": best,
                      "range_m": float(np.linalg.norm(self._target_pos(st, inst, best) - pos)), "guidance": "coordinate"}
                if best < 0:
                    ev["structure"] = inst.L.structures[-best - 1].name
                events.append(ev)
            if lk is None:
                pol = policies.get(eid)
                aim = getattr(pol, "aim_xy", None)
                vel = st.vel[eid]
                sp_xy = float(np.linalg.norm(vel[:2]))
                rel = pts - pos
                R = np.sqrt(np.sum(rel * rel, axis=1))
                ok = R <= acq
                rej = self.rejected.get(eid)
                if rej:
                    ok &= ~np.isin(keys, list(rej))
                if not np.any(ok):
                    continue
                if aim is not None:
                    # Target recognition in a dense installation: the seeker looks for the *designated* object
                    # at
                    # the intel aim point (nearest alive DAL object to it), not whatever DAL object enters the
                    # basket first; with the designated object destroyed it falls back to the next nearest.
                    d_aim = np.hypot(pts[:, 0] - aim[0], pts[:, 1] - aim[1])
                    if rej:  # recognised decoys are no longer the designated object
                        d_aim = np.where(np.isin(keys, list(rej)), np.inf, d_aim)
                    ok &= d_aim <= p.intel_gate_m
                    if np.any(d_aim <= p.intel_gate_m):
                        ok &= d_aim <= float(np.min(d_aim)) + 1e-6
                    pref = d_aim
                else:
                    pref = R
                if sp_xy > 1.0:
                    cosang = (rel[:, :2] @ vel[:2]) / (
                        np.maximum(np.linalg.norm(rel[:, :2], axis=1), 1e-6) * sp_xy
                    )
                    ok &= cosang >= np.cos(p.fov_half_rad)
                best = None
                for j in np.flatnonzero(ok)[np.argsort(pref[ok], kind="stable")]:
                    if not terrain_los(terrain, pos, pts[j] + np.array([0.0, 0.0, 3.0]), p.los_samples):
                        continue
                    # M5: buildings mask the seeker too (target's own box excluded; aim at roof centre + 0.5
                    # m)
                    kx = -int(keys[j]) - 1 if keys[j] < 0 else -1
                    if Lay.segment_blocked(pos, pts[j] + np.array([0.0, 0.0, 0.5]), exclude=kx):
                        continue
                    best = int(keys[j])
                    break
                if best is None:
                    continue
                off = rng.normal(0.0, self._sigma(eid), 2)
                lk = (best, off)
                self.lock[eid] = lk
                ev = {
                    "t": float(st.t),
                    "type": "RED_TERMINAL_LOCK",
                    "entity_id": eid,
                    "asset_id": best,
                    "range_m": float(np.linalg.norm(self._target_pos(st, inst, best) - pos)),
                }
                if best < 0:
                    ev["structure"] = inst.L.structures[-best - 1].name
                events.append(ev)
            ai, off = lk
            tgt = self._target_pos(st, inst, ai)
            tgt[:2] += off
            tgt[2] += 1.0
            rel = tgt - (st.nav_pos[eid] if self._coord(eid) else pos)
            dxy = float(np.linalg.norm(rel[:2]))
            hdg = float(np.arctan2(rel[1], rel[0])) if dxy > 0.5 else float(st.rpy[eid, 2])
            gamma = float(np.arctan2(rel[2], max(dxy, 1.0)))
            spd = max(float(st.speed[eid]), p.min_terminal_speed_mps)
            pol = policies.get(eid)
            spd = max(spd, float(getattr(pol, "speed", spd) or spd))
            commit = float(getattr(pol, "dive_commit_rad", 0.0) or 0.0)
            if eid not in self.committed and -gamma < commit:
                out[eid] = Intent(hdg, float(pos[2]), int(AltMode.ASL), spd, "cruise")
                continue
            if eid not in self.committed:
                self.committed.add(eid)
                events.append(
                    {
                        "t": float(st.t),
                        "type": "TERMINAL_DIVE",
                        "entity_id": eid,
                        "asset_id": int(ai),
                        "gamma_rad": gamma,
                    }
                )
            out[eid] = Intent(hdg, float(tgt[2]), int(AltMode.ASL), spd, "dive", gamma)
        return out
