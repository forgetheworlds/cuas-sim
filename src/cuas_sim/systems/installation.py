"""Installation dynamics: structure blast damage, secondary fires / sympathetic detonations, base services.

State per structure (vectorised over N): ``hp`` in [0, 1], ``alive`` (functional; destroyed at hp <= 0.5 like
the
Blue static sites), ``burning`` / ``burn_end_t``.  All draws come from the dedicated ``installation`` RNG
stream.

Blast (``apply_blast``): Hopkinson-Cranz on the distance from the burst to the structure box surface,
Z = max(R, 0.5) / W^(1/3); damage = Phi((z50 - Z) / sigma) [hardness class] x area factor [footprint vs a
small
warhead's kill footprint].  A protective wall/berm between burst and structure multiplies Z by
``WALL_Z_FACTOR``
for the shielded fraction of the structure's height (the part below the wall top); the exposed part above it
takes
the free-field load (damage is the height-weighted blend).

Secondary effects (``step``):
* fire: a damaged ignitable structure ignites with P = clip(ignite x damage, 0, 1) (fuel tanks: ignite = 2);
  a burning structure loses ``BURN_HP_RATE`` x susceptibility hp/s, radiates ``RADIANT_RATE`` hp/s (x the
  receiver's hardness-class fire susceptibility) to structures within ``RADIANT_RANGE_M`` (box-surface
  distance)
  and can spread to adjacent ignitable structures.  Fuel load lasts ``FIRE_DURATION_S``; it is consumed twice
  as
  fast (fire knocked down) while both a fire station and the water tower are functional, re-evaluated every
  tick.
  A structure burns once (``burnt_out``): no re-ignition of a burnt-out shell.
* sympathetic detonation: an ammunition magazine that is destroyed mass-detonates its net explosive weight
with
  probability ``p_secondary`` (hardness class; earth-covered igloos 0.25), else it burns / cooks off without a
  mass
  detonation (blast to all structures and to Blue static sites in WorldState).
* services: power (any generator plant + UPS holdover), C2 (primary TOC, needs power; handover to the
alternate TOC),
  comms (comms tower, needs power; SATCOM reroute).  ``service_effects`` exposes the resulting sensor outages
  and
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
    power: str = "ON"  # ON | UPS | OFF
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
        self.burnt_out = np.zeros(n, bool)
        self.burn_left = np.zeros(n)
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
            self._bb = (
                float(np.min((layout.cx - ext)[cm])) - 10.0,
                float(np.max((layout.cx + ext)[cm])) + 10.0,
                float(np.min((layout.cy - ext)[cm])) - 10.0,
                float(np.max((layout.cy + ext)[cm])) + 10.0,
                float(np.max((layout.z0 + layout.H)[cm])) + 10.0,
            )
        else:
            self._bb = (0.0, -1.0, 0.0, -1.0, -1e9)
        prov = [s.provides for s in layout.structures]
        self._prov = {
            k: np.array([k in p for p in prov], bool)
            for k in ("power", "c2", "comms", "comms_backup", "firefighting", "water", "fuel")
        }
        self.reset()

    def reset(self) -> None:
        self.hp[:] = 1.0
        self.alive[:] = True
        self.burning[:] = False
        self.burn_end[:] = 0.0
        self.burn_left[:] = 0.0
        self.burnt_out[:] = False
        self.detonated[:] = False
        self.svc = ServiceState()
        self._power_lost_t = None
        self._c2_lost_t = None
        self._comms_lost_t = None
        self.service_time = {"power_off_s": 0.0, "c2_degraded_s": 0.0, "comms_degraded_s": 0.0}
        self.alt_toc_alive = True
        self.fires_started = 0
        self.secondary_detonations = 0
        self.cookoffs = 0
        self.first_loss_t = {"power_off": None, "c2_degraded": None, "c2_lost": None, "comms_lost": None}
        self._fire_d: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ damage
    def _damage(
        self, k_idx: np.ndarray, dmg: np.ndarray, t: float, effector, cause: str, events, rng
    ) -> None:
        """Apply damage; blast hits emit STRUCTURE_HIT (>= 1e-3), continuous fire damage is silent except for
        the
        STRUCTURE_DESTROYED transition (keeps the event log O(hits), not O(ticks))."""
        quiet = cause == "fire"
        for k, d in zip(k_idx, dmg):
            k = int(k)
            if d <= (0.0 if quiet else 1e-3) or self.hp[k] <= 0.0:
                continue
            self.hp[k] = max(0.0, float(self.hp[k]) - float(d))
            s = self.L.structures[k]
            if not quiet:
                ev = {
                    "t": t,
                    "type": "STRUCTURE_HIT",
                    "structure_id": k,
                    "name": s.name,
                    "kind": s.kind,
                    "damage": float(d),
                    "hp": float(self.hp[k]),
                    "cause": cause,
                }
                if effector is not None:
                    ev["effector_id"] = int(effector)
                events.append(ev)
            if self.alive[k] and self.hp[k] <= KILL_HP:
                self.alive[k] = False
                events.append(
                    {
                        "t": t,
                        "type": "STRUCTURE_DESTROYED",
                        "structure_id": k,
                        "name": s.name,
                        "kind": s.kind,
                        "cause": cause,
                    }
                )
            if not self.burning[k] and not self.burnt_out[k] and self.L.ignite[k] > 0 and cause != "fire":
                p = float(np.clip(self.L.ignite[k] * d, 0.0, 1.0))
                if (not self.alive[k] and self.L.ignite[k] >= 1.0) or rng.random() < p:
                    self._ignite(k, t, events)

    def _ignite(self, k: int, t: float, events) -> None:
        if self.burning[k] or self.burnt_out[k]:
            return
        self.burning[k] = True
        ff = self._functional("firefighting") and self._functional("water")
        dur = FIRE_DURATION_S * (0.5 if ff else 1.0)
        self.burn_left[k] = FIRE_DURATION_S
        self.burn_end[k] = t + dur  # nominal (at ignition); actual end follows burn_left
        self.fires_started += 1
        s = self.L.structures[k]
        events.append(
            {
                "t": t,
                "type": "FIRE_START",
                "structure_id": k,
                "name": s.name,
                "kind": s.kind,
                "pos": [s.cx, s.cy, float(self.L.z0[k] + s.H)],
                "duration_s": dur,
                "suppressed": bool(ff),
            }
        )

    def _functional(self, svc: str) -> bool:
        m = self._prov[svc]
        return bool(np.any(m & self.alive))

    def apply_blast(
        self, burst, W_kg: float, t: float, effector, events, rng, cause: str = "warhead"
    ) -> None:
        """Hopkinson-Cranz blast from ``burst`` (3,) with charge ``W_kg`` against every structure."""
        if self.L.n == 0 or W_kg <= 0:
            return
        b = np.asarray(burst, float)
        R = np.maximum(self.L.box_distance(b[None, :])[0], 0.5)
        Z = R / max(W_kg, 1e-9) ** (1.0 / 3.0)
        near = np.flatnonzero(Z <= 12.0)
        if near.size == 0:
            return
        f_sh = self.L.shielded_fraction(b, near, float(b[2]))
        z50, zs = self.L.z50[near], self.L.zsig[near]
        d_open = norm.cdf((z50 - Z[near]) / zs)
        d_shield = norm.cdf((z50 - Z[near] * WALL_Z_FACTOR) / zs)
        dmg = ((1.0 - f_sh) * d_open + f_sh * d_shield) * self.L.area_factor[near]
        self._damage(near, dmg, t, effector, cause, events, rng)

    def near_base(self, p) -> bool:
        x0, x1, y0, y1, ztop = self._bb
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] <= ztop

    def contact_check(
        self, pos: np.ndarray, radius: np.ndarray, hob: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """For Red warhead carriers at ``pos`` (M, 3): (fuze mask (M,), nearest structure index (M,)).

        Contact fuze: box distance <= airframe radius on a contact-eligible structure; proximity (HOB) fuze
        only for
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
        # fires (fuel consumed at 2x while firefighting is available: re-evaluated every tick)
        if np.any(self.burning):
            ff = self._functional("firefighting") and self._functional("water")
            for k in np.flatnonzero(self.burning):
                k = int(k)
                self.burn_left[k] -= dt * (2.0 if ff else 1.0)
                if self.burn_left[k] <= 1e-9:
                    self.burning[k] = False
                    self.burnt_out[k] = True
                    events.append(
                        {"t": t, "type": "FIRE_OUT", "structure_id": k, "name": L.structures[k].name}
                    )
                    continue
                self._damage(
                    np.array([k]),
                    np.array([BURN_HP_RATE * L.fire_susc[k] * dt]),
                    t,
                    None,
                    "fire",
                    events,
                    rng,
                )
                d = self._fire_d.get(k)
                if d is None:
                    d = L.box_distance(np.array([[L.cx[k], L.cy[k], L.z0[k] + 1.0]]))[0]
                    d[k] = np.inf
                    self._fire_d[k] = d
                near = np.flatnonzero((d <= RADIANT_RANGE_M) & (L.fire_susc > 0))
                if near.size:
                    self._damage(near, RADIANT_RATE * L.fire_susc[near] * dt, t, None, "fire", events, rng)
                    sp = near[
                        (L.ignite[near] > 0)
                        & ~self.burning[near]
                        & ~self.burnt_out[near]
                        & (d[near] <= SPREAD_RANGE_M)
                    ]
                    for j in sp:
                        if rng.random() < SPREAD_RATE_PER_S * L.fire_susc[j] * dt * (0.5 if ff else 1.0):
                            self._ignite(int(j), t, events)
        # destroyed magazines: mass (sympathetic) detonation with P = p_secondary, else cook-off fire
        boom = np.flatnonzero((~self.alive) & (L.nek > 0) & (~self.detonated))
        for k in boom:
            k = int(k)
            self.detonated[k] = True  # resolved (whatever the outcome)
            s = L.structures[k]
            if rng.random() >= L.p_secondary[k]:
                self.cookoffs += 1
                events.append(
                    {
                        "t": t,
                        "type": "MAGAZINE_COOKOFF",
                        "structure_id": k,
                        "name": s.name,
                        "net_explosive_kg": float(L.nek[k]),
                    }
                )
                continue
            self.secondary_detonations += 1
            p = np.array([s.cx, s.cy, L.z0[k] + 1.0])
            events.append(
                {
                    "t": t,
                    "type": "SECONDARY_DETONATION",
                    "structure_id": k,
                    "name": s.name,
                    "net_explosive_kg": float(L.nek[k]),
                    "pos": p.tolist(),
                }
            )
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
                events.append(
                    {"t": t, "type": "SERVICE_STATE", "service": key, "state": new, "prev": getattr(sv, key)}
                )
                setattr(sv, key, new)
        fl = self.first_loss_t
        for key, cond in (
            ("power_off", power == "OFF"),
            ("c2_degraded", c2 != "PRIMARY"),
            ("c2_lost", c2 == "LOST"),
            ("comms_lost", comms == "LOST"),
        ):
            if cond and fl[key] is None:
                fl[key] = t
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

    def recovery_hours(self) -> dict[str, float]:
        """Post-strike restoration estimate [h] per capability (single repair crew per capability, parallel
        across
        capabilities): time to restore is the largest MTTR among the *required* structures that are
        functionally
        killed; partially damaged structures (damage > 0.2) add MTTR x damage.  Redundant providers (any one
        of N
        suffices, e.g. generator plants, TOC + alternate) take the minimum.  Illustrative doctrine-level
        values
        (``terrain.installation.REPAIR_H``); reported as an MOE, not simulated (it exceeds the engagement
        window).
        """
        L = self.L
        dmg = self.damage_frac()
        t_fix = np.where(~self.alive, L.repair_h, np.where(dmg > 0.2, L.repair_h * dmg, 0.0))
        kinds = np.array([s.kind for s in L.structures])

        def any_of(mask) -> float:  # redundant providers: the quickest one to restore
            return float(np.min(t_fix[mask])) if np.any(mask) else 0.0

        def all_of(mask) -> float:
            return float(np.max(t_fix[mask])) if np.any(mask) else 0.0

        power = any_of(self._prov["power"])
        c2 = 0.0 if self.alt_toc_alive and self.svc.c2 != "LOST" else any_of(self._prov["c2"])
        comms = any_of(self._prov["comms"])
        if np.any(self._prov["comms_backup"]):
            comms = min(comms, any_of(self._prov["comms_backup"]))
        # sortie generation needs a usable runway, POL (any tank) and the tower; shelters are not required
        runway = any_of(kinds == "runway")
        fuel = any_of(self._prov["fuel"] | (kinds == "fuel_tank"))
        airfield = max(runway, fuel, all_of(kinds == "atc_tower"))
        return {
            "power": power,
            "c2": c2,
            "comms": comms,
            "airfield_ops": airfield,
            "base_mission_capability": max(power, c2, comms, airfield),
        }

    def summary(self) -> dict:
        L = self.L
        dmg = self.damage_frac()
        rec = self.recovery_hours()
        fl = self.first_loss_t
        return {
            "mission_kill": {
                "power": fl["power_off"] is not None,
                "c2_degraded": fl["c2_degraded"] is not None,
                "c2_lost": fl["c2_lost"] is not None,
                "comms_lost": fl["comms_lost"] is not None,
            },
            "first_loss_t": dict(fl),
            "recovery_h": rec,
            "magazine_cookoffs": int(self.cookoffs),
            "decoys_destroyed": int(np.sum(~self.alive & L.decoy)),
            "decoy_hits": int(np.sum((dmg > 0.05) & L.decoy)),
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
