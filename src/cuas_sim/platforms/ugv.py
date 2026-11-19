"""GROUND_WHEELED / GROUND_TRACKED UGVs (SPEC §4.1 UGV hook, activated in Milestone 4).

* Terrain clamp: ``z = elevation(x, y) + h_chassis``; roll/pitch aligned to ``terrain.surface_normal``
  (body +Z = surface normal, body +X = heading projected onto the surface plane).
* Wheeled: kinematic bicycle ``psi_dot = v/L * tan(delta)`` with first-order steering lag and a steering
limit.
* Tracked: differential drive (left/right track speeds ``v -/+ omega*B/2`` each clipped to ``v_track_max``),
so it
  can pivot in place.
* Speed is scaled by the traversability cost of the current cell: ``v_allow = v_max / cost`` with
  ``cost = 1 + (slope/limit)^2`` (``terrain/traversability.py``); first-order speed lag with accel/brake
  limits.
* Impassable masking: a step whose end point falls in an ``inf``-cost cell (nearest grid node, the same nodes
A*
  plans over) is rejected -- the vehicle stops at its previous position with zero speed (it may still turn).
  This is what guarantees a UGV never enters an impassable cell.

Per-entity Python loop: N_ugv is tiny (<= a handful) and the grid lookups are O(1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.enums import PlatformType
from cuas_sim.core.registries import register_platform
from cuas_sim.terrain.traversability import cost_grid


@dataclass
class UgvParams:
    kind: str = "wheeled"
    v_max: float = 14.0  # m/s on flat ground
    a_max: float = 2.5  # m/s^2 accel
    a_brake: float = 5.0
    tau_v: float = 0.6  # s speed lag
    h_chassis: float = 0.6  # m (body origin above ground)
    wheelbase: float = 2.8  # m (bicycle)
    delta_max: float = np.deg2rad(32.0)
    tau_delta: float = 0.3  # s steering lag
    k_heading: float = 2.0  # heading-error -> steer / yaw-rate gain
    track_width: float = 2.2  # m (diff-drive)
    omega_max: float = 1.0  # rad/s pivot limit (tracked)


WHEELED = UgvParams()
TRACKED = UgvParams(
    kind="tracked", v_max=9.0, a_max=1.5, a_brake=4.0, tau_v=0.8, h_chassis=0.8, omega_max=0.9
)


def normal_aligned_rp(n: np.ndarray, yaw: float) -> tuple[float, float]:
    """(roll, pitch_noseup) so that body +Z = n for R = Rz(yaw) Ry(-pitch) Rx(roll) (core/coords.py)."""
    c, s = np.cos(yaw), np.sin(yaw)
    nx_h = c * n[0] + s * n[1]  # n expressed in the heading frame (Rz(yaw)^T n)
    ny_h = -s * n[0] + c * n[1]
    roll = -float(np.arcsin(np.clip(ny_h, -1.0, 1.0)))
    pitch = float(np.arctan2(-nx_h, n[2]))
    return roll, pitch


class _UgvBase:
    platform_type = PlatformType.UGV_W
    params: UgvParams = WHEELED

    def __init__(self, params: UgvParams | None = None):
        self.p = params or self.params
        self._cost_cache: dict[int, np.ndarray] = {}
        self.delta: dict[int, float] = {}

    def reset(self) -> None:
        self.delta.clear()

    def cost(self, terrain) -> np.ndarray:
        key = id(terrain)
        if key not in self._cost_cache:
            self._cost_cache = {key: cost_grid(terrain, self.p.kind)}
        return self._cost_cache[key]

    @staticmethod
    def cell(terrain, x: float, y: float) -> tuple[int, int]:
        ix = int(np.clip(np.rint((x - terrain.x0) / terrain.res), 0, terrain.nx - 1))
        iy = int(np.clip(np.rint((y - terrain.y0) / terrain.res), 0, terrain.ny - 1))
        return ix, iy

    def _yaw_rate(self, i: int, v: float, hdg_err: float, dt: float) -> float:
        raise NotImplementedError

    def step(self, state, idx, intents, terrain, wind_xyz, dt: float, events) -> None:
        p = self.p
        cost = self.cost(terrain)
        for k, i in enumerate(idx):
            i = int(i)
            if not state.alive[i]:
                continue
            it = intents[k]
            x, y = float(state.pos[i, 0]), float(state.pos[i, 1])
            yaw = float(state.rpy[i, 2])
            c_here = float(cost[self.cell(terrain, x, y)])
            v_allow = p.v_max / c_here if np.isfinite(c_here) else 0.0
            v_cmd = float(np.clip(it.desired_speed_mps, 0.0, v_allow))
            v = float(state.speed[i])
            dv = np.clip((v_cmd - v) / p.tau_v, -p.a_brake, p.a_max) * dt
            v = max(0.0, v + dv)
            hdg_err = float(wrap_pi(it.desired_heading_rad - yaw))
            r = self._yaw_rate(i, v, hdg_err, dt)
            v = self._limit_speed(v, r)
            yaw_new = float(wrap_pi(yaw + r * dt))
            xn = x + v * np.cos(yaw_new) * dt
            yn = y + v * np.sin(yaw_new) * dt
            xmin, ymin, xmax, ymax = terrain.bounds()
            blocked = not (xmin <= xn <= xmax and ymin <= yn <= ymax) or not np.isfinite(
                cost[self.cell(terrain, xn, yn)]
            )
            if blocked:
                if v > 0.5:
                    events.append({"t": float(state.t), "type": "UGV_BLOCKED", "entity_id": i})
                xn, yn, v = x, y, 0.0
            zn = float(terrain.elevation(xn, yn)) + p.h_chassis
            n = terrain.surface_normal(xn, yn)
            roll, pitch = normal_aligned_rp(np.asarray(n, float), yaw_new)
            state.vel[i] = ((xn - x) / dt, (yn - y) / dt, (zn - state.pos[i, 2]) / dt)
            state.pos[i] = (xn, yn, zn)
            state.rpy[i] = (roll, pitch, yaw_new)
            state.speed[i] = v
            state.load_factor_g[i] = 1.0
            state.energy[i] = max(0.0, float(state.energy[i]) - dt / 3600.0)


@register_platform("GROUND_WHEELED")
class UgvWheeledModel(_UgvBase):
    """Kinematic bicycle (front-wheel steer) with steering lag."""

    platform_type = PlatformType.UGV_W
    params = WHEELED

    def _yaw_rate(self, i, v, hdg_err, dt):
        p = self.p
        d_cmd = float(np.clip(p.k_heading * hdg_err, -p.delta_max, p.delta_max))
        d = self.delta.get(i, 0.0)
        d += (d_cmd - d) * min(1.0, dt / p.tau_delta)
        self.delta[i] = d
        return v / p.wheelbase * np.tan(d)

    def _limit_speed(self, v, r):
        return v


@register_platform("GROUND_TRACKED")
class UgvTrackedModel(_UgvBase):
    """Differential drive (skid-steer tracks): v = (vR+vL)/2, omega = (vR-vL)/B, |vL|,|vR| <= v_max."""

    platform_type = PlatformType.UGV_T
    params = TRACKED

    def _yaw_rate(self, i, v, hdg_err, dt):
        p = self.p
        return float(np.clip(p.k_heading * hdg_err, -p.omega_max, p.omega_max))

    def _limit_speed(self, v, r):
        # Track speeds v -/+ r*B/2 must stay within +/- v_max: reduce v so the outer track saturates first.
        half = abs(r) * self.p.track_width / 2.0
        return float(min(v, max(0.0, self.p.v_max - half)))


def model_for(platform_type: int):
    return UgvTrackedModel() if int(platform_type) == int(PlatformType.UGV_T) else UgvWheeledModel()
