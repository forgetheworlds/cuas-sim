"""M4: PettingZoo ParallelEnv API compliance + truth isolation of the evasion observations."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test  # noqa: E402

from cuas_sim.core.enums import Team  # noqa: E402
from cuas_sim.platforms.intent import Intent  # noqa: E402
from cuas_sim.rl.evasion import OBS_DIM, apply_action, scripted_action  # noqa: E402
from cuas_sim.rl.pettingzoo_env import EvasionParallelEnv  # noqa: E402


def test_parallel_api_test_passes():
    env = EvasionParallelEnv(duration_s=20.0)
    parallel_api_test(env, num_cycles=120)


def test_observation_ignores_unobserved_truth():
    """Moving a Blue site that is not a threat emitter (bunker truth) must not change any Red observation,
    while
    the Red ownship *nav* estimate does."""
    env = EvasionParallelEnv(duration_s=10.0)
    obs, _ = env.reset(seed=3, options={"order_index": 0})
    st = env.eng.state
    blue_static = np.flatnonzero(st.allocated & (st.team == Team.BLUE) & (st.dal_weight > 0))
    st.pos[blue_static, :2] += 500.0  # perturb truth of non-emitting Blue sites
    st.vel[blue_static] += 3.0
    obs2 = env._observe()
    for a in obs:
        assert obs[a].shape == (OBS_DIM,)
        assert np.array_equal(obs[a], obs2[a])
    s = env.slot[env.agents[0]]
    st.nav_vel[s] += 5.0
    assert not np.array_equal(env._observe()[env.agents[0]], obs[env.agents[0]])


def test_scripted_beam_and_dive_commit():
    o = np.zeros(OBS_DIM, np.float32)
    o[8], o[9], o[10] = 1.0, 1.0, 0.0  # interceptor dead ahead
    a = scripted_action(o, 0.0)
    assert abs(abs(a[0]) - 1.0) < 1e-6 and a[1] < 0  # 90 deg beam turn + descend
    o[19] = 1.0
    assert np.all(scripted_action(o, 0.0) == 0)  # no evasion in committed terminal dive
    it = Intent(0.3, 1000.0, 0, 35.0, "cruise")
    out = apply_action(it, [1.0, -1.0], False, False)
    assert out.desired_heading_rad == pytest.approx(0.3 + np.pi / 2) and out.desired_alt_m == pytest.approx(
        850.0
    )
