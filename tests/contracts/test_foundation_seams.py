"""Foundation seam contracts: OwnshipObs terrain/role, comms-gated SwarmOrder, role routing."""

from __future__ import annotations

import numpy as np

from cuas_sim.command.encoding import EGO_OBS_DIM, encode_ego_obs
from cuas_sim.command.observation import IntelTarget, build_ownship_obs
from cuas_sim.command.picture import IntentBuffers, SwarmOrder
from cuas_sim.core.registries import get_policy
from cuas_sim.policies.mlp_policy import ROLE_DECOY, ROLE_ISR, ROLE_STRIKE


class _Ramp:
    def elevation(self, x: float, y: float) -> float:
        return 0.1 * float(x)


def _obs(roles, linked=True, vel_x=50.0, terrain=None):
    n = len(roles)
    pos = np.zeros((n, 3))
    pos[:, 0] = np.arange(n) * 100.0
    pos[:, 2] = 100.0
    vel = np.zeros((n, 3))
    vel[:, 0] = vel_x
    return build_ownship_obs(
        np.arange(n, dtype=np.int32),
        pos,
        vel,
        np.ones(n, np.float32),
        np.zeros(n, np.int8),
        np.zeros(n, np.float32),
        np.full(n, linked, np.bool_),
        1.0,
        pad_width=n + 2,
        terrain=terrain,
        role=np.asarray(roles, np.int8),
    )


def test_ownship_obs_terrain_and_role() -> None:
    o = _obs([ROLE_ISR, ROLE_STRIKE], terrain=_Ramp())
    assert o.agl_m is not None and o.terrain_ahead_m is not None and o.role is not None
    assert o.agl_m.shape == (4,) and o.terrain_ahead_m.shape == (4, 2)
    assert o.role.tolist() == [ROLE_ISR, ROLE_STRIKE, -1, -1]
    assert np.isclose(o.agl_m[1], 100.0 - 10.0)
    assert np.isclose(o.terrain_ahead_m[0, 0], 15.0 - 100.0)
    assert np.isclose(o.terrain_ahead_m[0, 1], 35.0 - 100.0)
    bare = _obs([ROLE_ISR])
    assert bare.agl_m is None and bare.terrain_ahead_m is None


def test_swarm_order_is_frozen_and_comms_gated() -> None:
    order = SwarmOrder(issuer_slot=0, target_xy=(1.0, 2.0))
    assert order.posture == 2 and order.valid
    pol = get_policy("red.modular_mlp")(policy_params={"seed": 3})
    tgt = [IntelTarget("t", np.array([500.0, 0.0, 10.0]), 1.0)]
    res = {}
    for linked in (True, False):
        o = _obs([ROLE_ISR], linked=linked)
        res[linked] = pol.step(o, IntentBuffers.create(), intel_targets=tgt)
    assert isinstance(res[True], SwarmOrder) and res[True].issuer_slot == 0
    assert res[False] is None  # jammed commander issues nothing


def test_encoder_and_role_dispatch() -> None:
    tgt = [IntelTarget("t", np.array([500.0, 0.0, 10.0]), 1.0)]
    o = _obs([ROLE_ISR, ROLE_STRIKE, ROLE_DECOY], terrain=_Ramp())
    v = encode_ego_obs(o, 1, tgt, SwarmOrder(0, (500.0, 0.0)))
    assert v.shape == (EGO_OBS_DIM,) and np.all(np.abs(v) <= 5.0)
    pol = get_policy("red.modular_mlp")(policy_params={"seed": 1})
    intent = IntentBuffers.create()
    pol.step(o, intent, intel_targets=tgt)
    assert {ROLE_ISR, ROLE_STRIKE, ROLE_DECOY} <= set(pol._nets)
    assert pol._nets[ROLE_ISR].out_dim > pol._nets[ROLE_STRIKE].out_dim
