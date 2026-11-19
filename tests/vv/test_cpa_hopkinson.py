"""V&V-5: CPA no-tunneling at 100 m/s head-on; monotonic Hopkinson-Cranz damage."""

from __future__ import annotations

import numpy as np

from cuas_sim.systems.endgame import hopkinson_cranz_damage, hopkinson_cranz_Z, swept_cpa


def test_cpa_no_tunneling_head_on():
    # Two bodies 100 m/s head-on, 0.5 m radii, start 3 m apart along x — they cross within one 50 Hz tick
    dt = 0.02
    p_a = np.array([0.0, 0.0, 100.0])
    v_a = np.array([100.0, 0.0, 0.0])
    p_b = np.array([2.0, 0.0, 100.0])
    v_b = np.array([-100.0, 0.0, 0.0])
    t_star, d, pa, pb = swept_cpa(p_a, v_a, p_b, v_b, dt)
    assert d < 1e-6  # they occupy the same point at CPA
    assert 0.0 <= t_star <= dt
    # End-of-tick discrete check would miss: positions after dt are far apart
    pa_end = p_a + v_a * dt
    pb_end = p_b + v_b * dt
    d_end = np.linalg.norm(pa_end - pb_end)
    assert d_end > 1.5  # discrete end-of-tick would tunnel (sep grows after crossing)
    # HIT_TO_KILL threshold
    rsum = 0.5 + 0.5
    assert d <= rsum


def test_cpa_zero_outside_bounds():
    # Parallel non-intersecting
    p_a = np.array([0.0, 0.0, 0.0])
    v_a = np.array([10.0, 0.0, 0.0])
    p_b = np.array([0.0, 5.0, 0.0])
    v_b = np.array([10.0, 0.0, 0.0])
    _, d, _, _ = swept_cpa(p_a, v_a, p_b, v_b, 0.02)
    assert abs(d - 5.0) < 1e-9


def test_hopkinson_cranz_monotonic():
    W = 8.0
    zs = [hopkinson_cranz_Z(R, W) for R in (0.5, 1.0, 2.0, 5.0, 10.0)]
    dmgs = [hopkinson_cranz_damage(z, soft=True) for z in zs]
    assert all(dmgs[i] >= dmgs[i + 1] for i in range(len(dmgs) - 1))
    # Heavier warhead at same R → smaller Z → more damage
    assert hopkinson_cranz_damage(hopkinson_cranz_Z(3.0, 15.0), soft=True) > hopkinson_cranz_damage(
        hopkinson_cranz_Z(3.0, 2.0), soft=True
    )
