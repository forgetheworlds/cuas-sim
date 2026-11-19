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


@dataclass
class ShoradTurret:
    site_id: int
    params: ShoradParams = field(default_factory=ShoradParams)
    az: float = 0.0
    el: float = 0.0
    viewshed: object = None

    def reset(self) -> None:
        self.az = 0.0
        self.el = 0.0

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
        if (
            not state.alive[self.site_id]
            or state.ammo[self.site_id] <= 0
            or state.cooldown_s[self.site_id] > 0
        ):
            state.cooldown_s[self.site_id] = max(0.0, float(state.cooldown_s[self.site_id]) - dt)
            return bursts
        gun = state.pos[self.site_id]
        best = None
        best_r = 1e18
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


# Re-export V&V helpers
__all__ = ["ShoradTurret", "ShoradParams", "airburst_pk", "lead_error_from_jink"]
