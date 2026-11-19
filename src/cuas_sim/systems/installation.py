"""Installation dynamics: structure blast damage, secondary fires / sympathetic detonations, base services.

State per structure (vectorised over N): ``hp`` in [0, 1], ``alive`` (functional; destroyed at hp <= 0.5 like the
Blue static sites), ``burning`` / ``burn_end_t``.  All draws come from the dedicated ``installation`` RNG stream.

Blast (``apply_blast``): Hopkinson-Cranz on the distance from the burst to the structure box surface,
Z = max(R, 0.5) / W^(1/3), times ``WALL_Z_FACTOR`` when a protective wall/berm lies between burst and structure;
damage = Phi((z50 - Z) / sigma) [hardness class] x area factor [footprint vs a small warhead's kill footprint].

Secondary effects (``step``):
* fire: a damaged ignitable structure ignites with P = clip(ignite x damage, 0, 1) (fuel tanks: ignite = 2);
  a burning structure loses ``BURN_HP_RATE`` hp/s, radiates ``RADIANT_RATE`` hp/s to structures within
  ``RADIANT_RANGE_M`` (box-surface distance) and can spread to adjacent ignitable structures.  Duration
  ``FIRE_DURATION_S``, halved when both a fire station and the water tower are functional (firefighting).
* sympathetic detonation: an ammunition magazine that is destroyed detonates its net explosive weight once
  (blast to all structures and to Blue static sites in WorldState).
* services: power (any generator plant + UPS holdover), C2 (primary TOC, needs power; handover to the alternate TOC),
  comms (comms tower, needs power; SATCOM reroute).  ``service_effects`` exposes the resulting sensor outages and
  added C2 latency to the engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from cuas_sim.terrain.installation import WALL_Z_FACTOR, InstallationLayout

FIRE_DURATION_S = 240.0
BURN_HP_RATE = 0.004
RADIANT_RANGE_M = 25.0
RADIANT_RATE = 0.003
SPREAD_RATE_PER_S = 0.015
SPREAD_RANGE_M = 30.0
KILL_HP = 0.5


@dataclass
class ServiceState:
    power: str = "ON"   # ON | UPS | OFF
    c2: str = "PRIMARY"  # PRIMARY | HANDOVER | ALTERNATE | LOST
    comms: str = "PRIMARY"  # PRIMARY | REROUTE | BACKUP | LOST


class InstallationSystem:
    def __init__(self, layout: InstallationLayout):
        self.L = layout
        n = layout.n
        self.hp = np.ones(n)
        self.alive = np.ones(n, bool)
        self.burning = np.zeros(n, bool)
        self.burn_end = np.zeros(n)
        self.detonated = np.zeros(n, bool)
        sv = layout.services
        self.ups_s = float(sv.get("ups_holdover_s", 20.0))
        self.handover_s = float(sv.get("c2_handover_s", 30.0))
        self.reroute_s = float(sv.get("comms_reroute_s", 15.0))
        self.alt_lat = float(sv.get("c2_alt_latency_s", 1.0))
        self.backup_lat = float(sv.get("comms_backup_latency_s", 0.8))
        self.power_consumers = list(sv.get("power_consumers") or [])
        self.remote_sensors = list(sv.get("remote_sensors") or [])
        self.alt_toc_site = sv.get("alt_toc_site")
        # broad-phase bounding box of all contact-eligible structures (+ margin) for cheap per-tick rejection
        cm = layout.contact
        if np.any(cm):
            ext = np.hypot(layout.hl, layout.hw)
            self._bb = (float(np.min((layout.cx - ext)[cm])) - 10.0, float(np.max((layout.cx + ext)[cm])) + 10.0,
                        float(np.min((layout.cy - ext)[cm])) - 10.0, float(np.max((layout.cy + ext)[cm])) + 10.0,
                        float(np.max((layout.z0 + layout.H)[cm])) + 10.0)
        else:
            self._bb = (0.0, -1.0, 0.0, -1.0, -1e9)
        prov = [s.provides for s in layout.structures]
        self._prov = {k: np.array([k in p for p in prov], bool) for k in
                      ("power", "c2", "comms", "comms_backup", "firefighting", "water")}
        self.reset()

    def reset(self) -> None:
        self.hp[:] = 1.0
        self.alive[:] = True
        self.burning[:] = False
        self.burn_end[:] = 0.0
        self.detonated[:] = False
        self.svc = ServiceState()
        self._power_lost_t = None
        self._c2_lost_t = None
        self._comms_lost_t = None
        self.service_time = {"power_off_s": 0.0, "c2_degraded_s": 0.0, "comms_degraded_s": 0.0}
        self.alt_toc_alive = True
        self.fires_started = 0
        self.secondary_detonations = 0
        self._fire_d: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ damage
    def _damage(self, k_idx: np.ndarray, dmg: np.ndarray, t: float, effector, cause: str, events, rng) -> None:
        """Apply damage; blast hits emit STRUCTURE_HIT (>= 1e-3), continuous fire damage is silent except for the
        STRUCTURE_DESTROYED transition (keeps the event log O(hits), not O(ticks))."""
        quiet = cause == "fire"
        for k, d in zip(k_idx, dmg):
            k = int(k)
            if d <= (0.0 if quiet else 1e-3) or self.hp[k] <= 0.0:
                continue
            self.hp[k] = max(0.0, float(self.hp[k]) - float(d))
            s = self.L.structures[k]
            if not quiet:
                ev = {"t": t, "type": "STRUCTURE_HIT", "structure_id": k, "name": s.name, "kind": s.kind,
                      "damage": float(d), "hp": float(self.hp[k]), "cause": cause}
                if effector is not None:
                    ev["effector_id"] = int(effector)
                events.append(ev)
            if self.alive[k] and self.hp[k] <= KILL_HP:
                self.alive[k] = False
                events.append({"t": t, "type": "STRUCTURE_DESTROYED", "structure_id": k, "name": s.name,
                               "kind": s.kind, "cause": cause})
            if not self.burning[k] and self.L.ignite[k] > 0 and cause != "fire":
                p = float(np.clip(self.L.ignite[k] * d, 0.0, 1.0))
                if (not self.alive[k] and self.L.ignite[k] >= 1.0) or rng.random() < p:
                    self._ignite(k, t, events)

    def _ignite(self, k: int, t: float, events) -> None:
        self.burning[k] = True
        ff = self._functional("firefighting") and self._functional("water")
        dur = FIRE_DURATION_S * (0.5 if ff else 1.0)
        self.burn_end[k] = t + dur
        self.fires_started += 1
        s = self.L.structures[k]
        events.append({"t": t, "type": "FIRE_START", "structure_id": k, "name": s.name, "kind": s.kind,
                       "pos": [s.cx, s.cy, float(self.L.z0[k] + s.H)], "duration_s": dur, "suppressed": bool(ff)})

    def _functional(self, svc: str) -> bool:
        m = self._prov[svc]
        return bool(np.any(m & self.alive))

    def apply_blast(self, burst, W_kg: float, t: float, effector, events, rng, cause: str = "warhead") -> None:
        """Hopkinson-Cranz blast from ``burst`` (3,) with charge ``W_kg`` against every structure."""
        if self.L.n == 0 or W_kg <= 0:
            return
        b = np.asarray(burst, float)
        R = np.maximum(self.L.box_distance(b[None, :])[0], 0.5)
        Z = R / max(W_kg, 1e-9) ** (1.0 / 3.0)
        near = np.flatnonzero(Z <= 12.0)
        if near.size == 0:
            return
        masked = self.L.walls_between(b, np.column_stack([self.L.cx[near], self.L.cy[near]]), float(b[2]))
        Zn = Z[near] * np.where(masked, WALL_Z_FACTOR, 1.0)
        dmg = norm.cdf((self.L.z50[near] - Zn) / self.L.zsig[near]) * self.L.area_factor[near]
        self._damage(near, dmg, t, effector, cause, events, rng)

    def near_base(self, p) -> bool:
        x0, x1, y0, y1, ztop = self._bb
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] <= ztop

    def contact_check(self, pos: np.ndarray, radius: np.ndarray, hob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For Red warhead carriers at ``pos`` (M, 3): (fuze mask (M,), nearest structure index (M,)).

        Contact fuze: box distance <= airframe radius on a contact-eligible structure; proximity (HOB) fuze only for
        diving strikes (``hob`` > 0) and only on alive structures."""
        if self.L.n == 0 or len(pos) == 0:
            return np.zeros(len(pos), bool), np.full(len(pos), -1)
        d = self.L.box_distance(pos)
        d = np.where(self.L.contact[None, :], d, np.inf)
        j = np.argmin(d, axis=1)
        dm = d[np.arange(len(pos)), j]
        fuze = (dm <= radius) | ((hob > 0) & (dm <= radius + hob) & self.alive[j])
        return fuze, j

    # ------------------------------------------------------------------ per-tick dynamics
    def step(self, t: float, dt: float, events, rng, state=None, static_ids=None, blast_slots=None) -> None:
        L = self.L
        # fires
        if np.any(self.burning):
            for k in np.flatnonzero(self.burning):
                k = int(k)
                if t >= self.burn_end[k]:
                    self.burning[k] = False
                    events.append({"t": t, "type": "FIRE_OUT", "structure_id": k, "name": L.structures[k].name})
                    continue
                self._damage(np.array([k]), np.array([BURN_HP_RATE * dt]), t, None, "fire", events, rng)
                d = self._fire_d.get(k)
                if d is None:
                    d = L.box_distance(np.array([[L.cx[k], L.cy[k], L.z0[k] + 1.0]]))[0]
                    d[k] = np.inf
                    self._fire_d[k] = d
                near = np.flatnonzero(d <= RADIANT_RANGE_M)
                if near.size:
                    self._damage(near, np.full(near.size, RADIANT_RATE * dt), t, None, "fire", events, rng)
                    sp = near[(L.ignite[near] > 0) & ~self.burning[near] & (d[near] <= SPREAD_RANGE_M)]
                    ff = self._functional("firefighting") and self._functional("water")
                    for j in sp:
                        if rng.random() < SPREAD_RATE_PER_S * dt * (0.5 if ff else 1.0):
                            self._ignite(int(j), t, events)
        # sympathetic detonation of destroyed magazines
        boom = np.flatnonzero((~self.alive) & (L.nek > 0) & (~self.detonated))
        for k in boom:
            k = int(k)
            self.detonated[k] = True
            self.secondary_detonations += 1
            s = L.structures[k]
            p = np.array([s.cx, s.cy, L.z0[k] + 1.0])
            events.append({"t": t, "type": "SECONDARY_DETONATION", "structure_id": k, "name": s.name,
                           "net_explosive_kg": float(L.nek[k]), "pos": p.tolist()})
            self.hp[k] = 0.0
            self.apply_blast(p, float(L.nek[k]), t, None, events, rng, cause="secondary")
            if blast_slots is not None:
                blast_slots(p, float(L.nek[k]), t, events)
        self._update_services(t, dt, events, state)

    def _update_services(self, t: float, dt: float, events, state) -> None:
        sv = self.svc
        gen_ok = self._functional("power")
        if gen_ok:
            power = "ON"
            self._power_lost_t = None
        else:
            if self._power_lost_t is None:
                self._power_lost_t = t
            power = "UPS" if t - self._power_lost_t < self.ups_s else "OFF"
        toc_ok = self._functional("c2") and power != "OFF"
        alt_ok = self.alt_toc_alive
        if toc_ok:
            c2 = "PRIMARY"
            self._c2_lost_t = None
        else:
            if self._c2_lost_t is None:
                self._c2_lost_t = t
            c2 = ("HANDOVER" if t - self._c2_lost_t < self.handover_s else "ALTERNATE") if alt_ok else "LOST"
        tower_ok = self._functional("comms") and power != "OFF"
        if tower_ok:
            comms = "PRIMARY"
            self._comms_lost_t = None
        else:
            if self._comms_lost_t is None:
                self._comms_lost_t = t
            backup = self._functional("comms_backup")
            comms = ("REROUTE" if t - self._comms_lost_t < self.reroute_s else "BACKUP") if backup else "LOST"
        for key, new in (("power", power), ("c2", c2), ("comms", comms)):
            if getattr(sv, key) != new:
                events.append({"t": t, "type": "SERVICE_STATE", "service": key, "state": new,
                               "prev": getattr(sv, key)})
                setattr(sv, key, new)
        if power == "OFF":
            self.service_time["power_off_s"] += dt
        if c2 != "PRIMARY":
            self.service_time["c2_degraded_s"] += dt
        if comms != "PRIMARY":
            self.service_time["comms_degraded_s"] += dt

    # ------------------------------------------------------------------ engine-facing effects
    def offline_sites(self) -> set[str]:
        """Blue site names whose function is unavailable this tick (power / remote-feed dependencies)."""
        out: set[str] = set()
        if self.svc.power == "OFF":
            out.update(self.power_consumers)
        if self.svc.comms in ("REROUTE", "LOST"):
            out.update(self.remote_sensors)
        return out

    def interceptor_hold(self) -> bool:
        """No engagement authority for the interceptor layer while C2 is being handed over or lost."""
        return self.svc.c2 in ("HANDOVER", "LOST")

    def extra_c2_latency_s(self) -> float:
        x = 0.0
        if self.svc.c2 == "ALTERNATE":
            x += self.alt_lat
        if self.svc.comms == "BACKUP":
            x += self.backup_lat
        return x

    def damage_frac(self) -> np.ndarray:
        d = 1.0 - np.clip(self.hp, 0.0, 1.0)
        return np.maximum(d, (~self.alive).astype(float))

    def summary(self) -> dict:
        L = self.L
        dmg = self.damage_frac()
        return {
            "structures_total": int(L.n),
            "structures_destroyed": int(np.sum(~self.alive)),
            "structures_damaged": int(np.sum(dmg > 0.05)),
            "fires_started": int(self.fires_started),
            "secondary_detonations": int(self.secondary_detonations),
            "structure_cost_lost": float(np.sum(L.cost[~self.alive])),
            "service_time_s": dict(self.service_time),
            "final_services": {"power": self.svc.power, "c2": self.svc.c2, "comms": self.svc.comms},
            "per_structure": {L.structures[k].name: round(float(dmg[k]), 4) for k in np.flatnonzero(dmg > 0)},
        }
