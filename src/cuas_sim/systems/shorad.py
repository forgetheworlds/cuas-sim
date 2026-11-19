"""SHORAD_TURRET: slew, servo jitter, ballistic lead + wind, geometric airburst Pk (SPEC §5.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cuas_sim.core.enums import Mode
from cuas_sim.systems.endgame import airburst_pk, lead_error_from_jink
from cuas_sim.systems.guidance import can_engage


@dataclass
class ShoradParams:
    muzzle_mps: float = 1000.0
    max_range_m: float = 2500.0
    slew_rad_s: float = np.deg2rad(90.0)
    servo_jitter_rad: float = np.deg2rad(0.3)
    sigma_disp_rad: float = np.deg2rad(0.4)
    r_cone_m: float = 15.0
    n_sub: int = 150
    a_proj_m2: float = 0.2
    burst_cost: float = 500.0
    cooldown_s: float = 1.2
    ammo: int = 40
    # --- M5-scale calibrated gun (Revolver Gun Mk3 / Skynex class; docs/CALIBRATION.md) ---
    calibrated: bool = False
    slew_el_rad_s: float | None = None  # separate elevation rate (None = slew_rad_s)
    rounds_per_burst: int = 1
    rof_rpm: float = 0.0
    reload_s: float = 0.0  # magazine (ready rounds) reload time; 0 = no reload
    round_cost: float = 0.0
    self_destruct_s: float = 8.2  # AHEAD self-destruct (~5 km)
    decel_len_m: float = 7950.0  # projectile velocity e-folding length: v(s) = v0 exp(-s/L) (~720 m/s at 3 km)
    align_tol_rad: float = float(np.deg2rad(0.5))
    open_fire_range_m: float | None = None  # calibrated: fire only inside this slant range (doctrine vs small UAS)


@dataclass
class ShoradTurret:
    site_id: int
    params: ShoradParams = field(default_factory=ShoradParams)
    az: float = 0.0
    el: float = 0.0
    viewshed: object = None
    reload_until: float = -1.0
    rounds_fired: int = 0
    engagements: int = 0

    def reset(self) -> None:
        self.az = 0.0
        self.el = 0.0
        self.reload_until = -1.0
        self.rounds_fired = 0
        self.engagements = 0

    # ---------------------------------------------------------------- calibrated exterior ballistics
    def tof_at(self, s_m: float) -> float:
        """Time of flight to slant range s with exponential velocity decay v = v0 exp(-s/L)."""
        p = self.params
        L = p.decel_len_m
        return float(L / p.muzzle_mps * (np.exp(s_m / L) - 1.0))

    def _lead_point_cal(self, track_pos, track_vel, gun_pos, wind_xy):
        t_tof = self.tof_at(float(np.linalg.norm(track_pos - gun_pos)))
        for _ in range(3):
            p_lead = track_pos + track_vel * t_tof
            p_lead = p_lead + np.array([wind_xy[0], wind_xy[1], 0.0]) * t_tof
            t_tof = self.tof_at(float(np.linalg.norm(p_lead - gun_pos)))
        return p_lead, t_tof

    def _lead_point(self, track_pos, track_vel, gun_pos, wind_xy, rng):
        rel = track_pos - gun_pos
        R = float(np.linalg.norm(rel))
        t_tof = R / max(self.params.muzzle_mps, 1.0)
        # Iterate once for closing
        for _ in range(2):
            p_lead = track_pos + track_vel * t_tof
            p_lead = p_lead + np.array([wind_xy[0], wind_xy[1], 0.0]) * t_tof
            R2 = float(np.linalg.norm(p_lead - gun_pos))
            t_tof = R2 / max(self.params.muzzle_mps, 1.0)
        # Ballistic angular dispersion
        d_az = float(rng.normal(0, self.params.sigma_disp_rad))
        d_el = float(rng.normal(0, self.params.sigma_disp_rad))
        return p_lead, t_tof, d_az, d_el

    def step(self, state, tracks, defense_order, wind_mean, rng, events, t: float, dt: float) -> list[dict]:
        """Slew toward highest-priority authorized track; fire airburst when on target.

        Returns list of burst dicts for endgame evaluation: {burst_pos, r_cone, n_sub, a_proj, t_tof}.
        Uses can_engage identically to interceptor fire control.
        """
        bursts = []
        p = self.params
        if p.calibrated and state.ammo[self.site_id] <= 0 and p.reload_s > 0 and state.alive[self.site_id]:
            if self.reload_until < 0:
                self.reload_until = t + p.reload_s
                events.append({"t": t, "type": "SHORAD_RELOAD_START", "entity_id": int(self.site_id)})
            elif t >= self.reload_until:
                state.ammo[self.site_id] = p.ammo
                self.reload_until = -1.0
                events.append({"t": t, "type": "SHORAD_RELOADED", "entity_id": int(self.site_id)})
        if not state.alive[self.site_id] or state.ammo[self.site_id] <= 0 or state.cooldown_s[self.site_id] > 0:
            state.cooldown_s[self.site_id] = max(0.0, float(state.cooldown_s[self.site_id]) - dt)
            return bursts
        gun = state.pos[self.site_id]
        best = None
        best_r = 1e18
        if len(tracks) > 4:
            # Broad phase: tracks beyond max range + 1 m can never pass can_engage's range gate
            tp = np.array([tr["pos"] for tr in tracks])
            rr = np.sqrt(np.sum((tp - gun) ** 2, axis=1))
            tracks = [tr for tr, r in zip(tracks, rr) if r <= p.max_range_m + 1.0]
        if p.calibrated:  # the gun fires only on its own fire-control radar/EO lock, never on a bare cue
            tracks = [tr for tr in tracks if tr.get("fc_lock", False)]
        for tr in tracks:
            gate = can_engage(
                {
                    "alive": True,
                    "ammo": int(state.ammo[self.site_id]),
                    "cooldown_s": float(state.cooldown_s[self.site_id]),
                    "mode": Mode.CRUISE,
                    "energy": 1.0,
                    "pos": gun,
                    "viewshed": self.viewshed,
                },
                {
                    "confirmed": tr.get("confirmed", True),
                    "authorized": tr.get("authorized", True),
                    "pos": tr["pos"],
                    "vel": tr["vel"],
                    "range_m": float(np.linalg.norm(tr["pos"] - gun)),
                    "closing": True,
                    "is_false": tr.get("is_false", False),
                },
                {
                    "wcs": defense_order.get("wcs", 2),
                    "min_range_m": 50.0,
                    "max_range_m": p.max_range_m,
                    "allow_false_tracks": defense_order.get("allow_false_tracks", False),
                },
            )
            if not gate.ok:
                continue
            r = float(np.linalg.norm(tr["pos"] - gun))
            if r < best_r:
                best_r, best = r, tr
        if best is None:
            state.cooldown_s[self.site_id] = max(0.0, float(state.cooldown_s[self.site_id]) - dt)
            return bursts
        if p.calibrated:
            return self._fire_calibrated(state, best, gun, wind_mean, rng, events, t, dt)
        p_lead, t_tof, d_az, d_el = self._lead_point(best["pos"], best["vel"], gun, wind_mean, rng)
        rel = p_lead - gun
        az_cmd = float(np.arctan2(rel[1], rel[0])) + float(rng.normal(0, p.servo_jitter_rad)) + d_az
        el_cmd = float(np.arcsin(np.clip(rel[2] / max(np.linalg.norm(rel), 1e-6), -1, 1))) + d_el
        # Slew
        daz = ((az_cmd - self.az + np.pi) % (2 * np.pi)) - np.pi
        del_ = el_cmd - self.el
        step = p.slew_rad_s * dt
        self.az += float(np.clip(daz, -step, step))
        self.el += float(np.clip(del_, -step, step))
        # Fire when roughly aligned
        if abs(daz) < np.deg2rad(2.0) and abs(del_) < np.deg2rad(2.0) and t_tof < 6.0:
            # Burst point along barrel at t_tof
            los = np.array(
                [np.cos(self.el) * np.cos(self.az), np.cos(self.el) * np.sin(self.az), np.sin(self.el)]
            )
            burst_pos = gun + los * (p.muzzle_mps * t_tof)
            # Wind drift on shell
            burst_pos = burst_pos + np.array([wind_mean[0], wind_mean[1], 0.0]) * t_tof
            bursts.append(
                {
                    "site_id": self.site_id,
                    "burst_pos": burst_pos,
                    "t_tof": t_tof,
                    "r_cone": p.r_cone_m,
                    "n_sub": p.n_sub,
                    "a_proj": p.a_proj_m2,
                    "track_slot": best["slot"],
                }
            )
            state.ammo[self.site_id] = int(state.ammo[self.site_id]) - 1
            state.cooldown_s[self.site_id] = p.cooldown_s
            events.append(
                {
                    "t": t,
                    "type": "SHORAD_BURST",
                    "entity_id": int(self.site_id),
                    "track_id": int(best["slot"]),
                    "t_tof": t_tof,
                }
            )
        else:
            state.cooldown_s[self.site_id] = max(0.0, float(state.cooldown_s[self.site_id]) - dt)
        return bursts


    def _fire_calibrated(self, state, best, gun, wind_mean, rng, events, t: float, dt: float) -> list[dict]:
        """Revolver-gun engagement: slew (separate az/el rates) onto the ballistic lead point, then fire a burst of
        ``rounds_per_burst`` AHEAD rounds at ``rof_rpm``.  Each round has its own ballistic dispersion (ammo spec
        <= 1 mil) on top of a burst-common servo/FC pointing error, and is time-fuzed to eject its 152
        sub-projectiles just ahead of the predicted intercept point (cone radius ``r_cone_m``)."""
        p = self.params
        bursts: list[dict] = []
        p_lead, t_tof = self._lead_point_cal(best["pos"], best["vel"], gun, wind_mean)
        rel = p_lead - gun
        R = float(np.linalg.norm(rel))
        az_cmd = float(np.arctan2(rel[1], rel[0]))
        el_cmd = float(np.arcsin(np.clip(rel[2] / max(R, 1e-6), -1, 1)))
        daz = ((az_cmd - self.az + np.pi) % (2 * np.pi)) - np.pi
        del_ = el_cmd - self.el
        s_az = p.slew_rad_s * dt
        s_el = (p.slew_el_rad_s or p.slew_rad_s) * dt
        self.az += float(np.clip(daz, -s_az, s_az))
        self.el += float(np.clip(del_, -s_el, s_el))
        aligned = abs(daz) < p.align_tol_rad and abs(del_) < p.align_tol_rad
        in_range = p.open_fire_range_m is None or R <= p.open_fire_range_m
        if not (aligned and in_range and t_tof < p.self_destruct_s):
            state.cooldown_s[self.site_id] = max(0.0, float(state.cooldown_s[self.site_id]) - dt)
            return bursts
        n = int(min(p.rounds_per_burst, int(state.ammo[self.site_id])))
        dt_round = 60.0 / p.rof_rpm if p.rof_rpm > 0 else 0.0
        e_az = float(rng.normal(0, p.servo_jitter_rad))
        e_el = float(rng.normal(0, p.servo_jitter_rad))
        disp = rng.normal(0, p.sigma_disp_rad, (n, 2))
        v_tr = np.asarray(best["vel"], float)
        for j in range(n):
            # the FC keeps tracking through the burst: round j is laid on the CV-predicted point j*dt_round later
            pj = p_lead + v_tr * (j * dt_round)
            rj = pj - gun
            Rj = float(np.linalg.norm(rj))
            a = float(np.arctan2(rj[1], rj[0])) + e_az + disp[j, 0]
            e = float(np.arcsin(np.clip(rj[2] / max(Rj, 1e-6), -1, 1))) + e_el + disp[j, 1]
            los = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            bursts.append({"site_id": self.site_id, "burst_pos": gun + los * Rj, "t_tof": t_tof + j * dt_round,
                           "r_cone": p.r_cone_m, "n_sub": p.n_sub, "a_proj": None, "track_slot": best["slot"]})
        state.ammo[self.site_id] = int(state.ammo[self.site_id]) - n
        state.cooldown_s[self.site_id] = n * dt_round + p.cooldown_s
        self.rounds_fired += n
        self.engagements += 1
        events.append({"t": t, "type": "SHORAD_BURST", "entity_id": int(self.site_id), "track_id": int(best["slot"]),
                       "t_tof": t_tof, "rounds": n, "range_m": R})
        return bursts


# Re-export V&V helpers
__all__ = ["ShoradTurret", "ShoradParams", "airburst_pk", "lead_error_from_jink"]
