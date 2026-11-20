"""Modular per-role pure-NumPy MLP policy (TRUTH ISOLATION: no core.state)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.encoding import (
    EGO_OBS_DIM,
    ISR_CMD_DIM,
    RED_ACT_DIM,
    decode_red_action,
    encode_ego_obs,
    resolve_order_aimpoint,
)
from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import IntentBuffers, OwnshipObs, SwarmOrder, TacticalPicture
from cuas_sim.core.registries import register_policy
from cuas_sim.policies.deconflict import apply_formation_separation

# Mirrors cuas_sim.core.state.Role integer values (not imported: truth isolation).
ROLE_ISR = 1
ROLE_RELAY = 2
ROLE_STRIKE = 3
ROLE_DECOY = 4
_ROLE_NAMES = {ROLE_ISR: "ISR", ROLE_RELAY: "RELAY", ROLE_STRIKE: "STRIKE", ROLE_DECOY: "DECOY"}
_ALT_AGL = 1
_MODE_ORBIT = 4


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve(path: Any) -> Path | None:
    p = Path(str(path))
    for cand in (p, _REPO_ROOT / p):
        if cand.is_file():
            return cand
    return None


class NumpyMlp:
    """2-hidden-layer tanh MLP."""

    def __init__(self, w1, b1, w2, b2, w3, b3) -> None:  # type: ignore[no-untyped-def]
        self.W1, self.b1 = w1, b1
        self.W2, self.b2 = w2, b2
        self.W3, self.b3 = w3, b3

    @property
    def in_dim(self) -> int:
        return int(self.W1.shape[0])

    @property
    def out_dim(self) -> int:
        return int(self.W3.shape[1])

    def forward(self, x: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        h = np.tanh(np.asarray(x, dtype=np.float64) @ self.W1 + self.b1)
        h = np.tanh(h @ self.W2 + self.b2)
        return np.tanh(h @ self.W3 + self.b3)  # type: ignore[no-any-return]

    def save_npz(self, path: str | Path) -> None:
        np.savez(str(path), W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)

    @classmethod
    def load_npz(cls, path: str | Path) -> NumpyMlp:
        with np.load(str(path)) as d:
            return cls(
                *(np.array(d[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
            )

    @classmethod
    def random_init(cls, in_dim: int, out_dim: int, hidden: int = 64, seed: int = 0) -> NumpyMlp:
        rng = np.random.default_rng(seed)

        def w(i: int, o: int) -> NDArray[np.float64]:
            return rng.normal(0.0, np.sqrt(1.0 / i), size=(i, o))

        return cls(
            w(in_dim, hidden),
            np.zeros(hidden),
            w(hidden, hidden),
            np.zeros(hidden),
            0.1 * w(hidden, out_dim),
            np.zeros(out_dim),
        )


@register_policy("red.modular_mlp")
class RolePolicyRouter:
    """Dispatches each drone to a per-role NumpyMlp; ISR also emits a SwarmOrder."""

    def __init__(
        self,
        *,
        policy_params: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        params = dict(policy_params or {})
        self.role_weights: dict[Any, str] = dict(params.get("role_weights", {}))
        self.weights_path: str | None = params.get("weights_path")
        self.hidden = int(params.get("hidden", 64))
        self.seed = int(params.get("seed", 0))
        self.default_role = int(params.get("default_role", ROLE_STRIKE))
        self.raw_decode = bool(params.get("raw_decode", False))
        self._nets: dict[int, NumpyMlp] = {}
        self.last_order: SwarmOrder | None = None

    def reset(self) -> None:
        self.last_order = None

    def _net(self, role: int) -> NumpyMlp:
        net = self._nets.get(role)
        if net is None:
            name = _ROLE_NAMES.get(role, "STRIKE")
            path = self.role_weights.get(name) or self.role_weights.get(role) or self.weights_path
            resolved = _resolve(path) if path else None
            if resolved is not None:
                net = NumpyMlp.load_npz(resolved)
            else:
                out = RED_ACT_DIM + (ISR_CMD_DIM if role == ROLE_ISR else 0)
                net = NumpyMlp.random_init(EGO_OBS_DIM, out, self.hidden, self.seed + role)
            self._nets[role] = net
        return net

    def step(
        self,
        obs: OwnshipObs,
        intent: IntentBuffers,
        *,
        intel_targets: Sequence[IntelTarget] = (),
        picture: TacticalPicture | None = None,
        swarm_order: Any = None,
    ) -> SwarmOrder | None:
        _ = picture
        order_out: SwarmOrder | None = None
        for row in range(int(obs.slots.shape[0])):
            slot = int(obs.slots[row])
            if slot < 0:
                continue
            role = int(obs.role[row]) if obs.role is not None else self.default_role
            net = self._net(role)
            x = encode_ego_obs(obs, row, intel_targets, swarm_order)
            out = net.forward(x)
            px, py = float(obs.nav_pos[row, 0]), float(obs.nav_pos[row, 1])
            vx, vy = float(obs.nav_vel[row, 0]), float(obs.nav_vel[row, 1])
            hdg = float(np.arctan2(vy, vx)) if (vx or vy) else 0.0
            act = out[:RED_ACT_DIM].astype(np.float32)
            comms = bool(obs.comms_linked[row])
            if self.raw_decode:
                h, alt, mode_alt, spd, man = decode_red_action(act, hdg)
            elif role == ROLE_STRIKE:
                aim_x, aim_y, target_z, dist_tgt, _ = resolve_order_aimpoint(
                    px, py, intel_targets, swarm_order, comms
                )
                ref_brg = math.atan2(aim_y - py, aim_x - px)
                h, alt, mode_alt, spd, man = decode_red_action(
                    act,
                    hdg,
                    min_speed_mps=45.0,
                    max_speed_mps=75.0,
                    ref_bearing_rad=ref_brg,
                    dist_to_target_m=dist_tgt,
                    target_z_m=target_z,
                )
            elif role == ROLE_DECOY:
                aim_x, aim_y, _, _, _ = resolve_order_aimpoint(
                    px, py, intel_targets, swarm_order, comms
                )
                ref_brg = math.atan2(aim_y - py, aim_x - px)
                h, alt, mode_alt, spd, man = decode_red_action(
                    act,
                    hdg,
                    min_speed_mps=35.0,
                    max_speed_mps=65.0,
                    ref_bearing_rad=ref_brg,
                    dist_to_target_m=9999.0,
                )
                alt = max(60.0, min(250.0, alt))
            elif role == ROLE_ISR:
                cx, cy, rad = -1100.0, -300.0, 400.0
                rx, ry = px - cx, py - cy
                r = max(math.hypot(rx, ry), 1.0)
                urx, ury = rx / r, ry / r
                utx, uty = -ury, urx
                rg = max(-1.5, min(1.5, 1.2 * (rad - r) / rad))
                h = math.atan2(uty + rg * ury, utx + rg * urx)
                alt = 320.0 + 60.0 * float(out[1])
                mode_alt = _ALT_AGL
                spd = 35.0
                man = _MODE_ORBIT
            else:
                h, alt, mode_alt, spd, man = decode_red_action(act, hdg)
            intent.heading_rad[slot] = h
            intent.alt_m[slot] = alt
            intent.alt_mode[slot] = mode_alt
            intent.speed_mps[slot] = spd
            intent.maneuver_mode[slot] = man
            if (
                role == ROLE_ISR
                and out.shape[0] >= RED_ACT_DIM + ISR_CMD_DIM
                and comms
                and intel_targets
            ):
                c = out[RED_ACT_DIM:]
                ranked = sorted(intel_targets, key=lambda t: float(t.dal_weight), reverse=True)
                top = ranked[: min(2, len(ranked))]
                tgt = top[0] if (len(top) == 1 or float(c[2]) >= -0.35) else top[1]
                order_out = SwarmOrder(
                    issuer_slot=slot,
                    target_xy=(float(tgt.pos_enu[0]), float(tgt.pos_enu[1])),
                    flank_offset_m=float(c[0]) * 450.0,
                    posture=2 if float(c[1]) >= -0.2 else 1,
                    t_issued=float(obs.t),
                    valid=True,
                )
        apply_formation_separation(obs, intent, alt_stagger_m=4.0)
        self.last_order = order_out
        return order_out


__all__ = ["NumpyMlp", "RolePolicyRouter"]
