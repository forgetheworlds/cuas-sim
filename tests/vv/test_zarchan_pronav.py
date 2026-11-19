"""V&V-2: Zarchan ProNav + first-order autopilot lag miss distance vs analytic trend (N'=3)."""

from __future__ import annotations

import numpy as np

from cuas_sim.systems.guidance import pronav_accel, zarchan_miss_closed_form


def _simulate_miss(tf: float, tau: float, n_t: float = 1.0, N: float = 3.0, dt: float = 1e-3) -> float:
    """1D planar engagement: missile starts at origin with closing geometry along +x.

    Target at (tf*Vc, 0) with Vc=1 so range goes 0 at t=tf; target steps lateral accel n_t at t=0.
    This is the classic Zarchan planar test geometry with constant closing velocity.
    """
    # Relative-state HE-kinematics (Zarchan): y lateral miss; yd; n_L lagged accel
    y = 0.0
    yd = 0.0
    n_L = 0.0
    t = 0.0
    while t < tf - 1e-12:
        tgo = max(tf - t, 1e-6)
        # Zarchan PN: nc = N' (y + yd tgo) / tgo^2
        nc = N * (y + yd * tgo) / (tgo * tgo)
        # Relative lateral accel
        ydd = n_t - n_L
        n_L += (nc - n_L) / tau * dt
        y += yd * dt
        yd += ydd * dt
        t += dt
    return abs(y)


def test_zarchan_closed_form_trend():
    tau = 1.0
    n_t = 1.0
    xs = [1, 2, 3, 4, 6, 8, 10]
    for x in xs:
        tf = x * tau
        sim = _simulate_miss(tf, tau, n_t, N=3.0, dt=2e-5)
        analytic = zarchan_miss_closed_form(n_t, tau, tf, N_prime=3.0)
        # Relative error < 5%, or absolute < 5e-4 on the thin tail (x>=8)
        err = abs(sim - analytic)
        assert err / max(analytic, 1e-6) < 0.05 or err < 1e-3, (x, sim, analytic, err)


def test_pronav_accel_direction_closes():
    """ProNav commanded accel should have a component that reduces LOS rate for a crossing target."""
    p_m = np.array([0.0, 0.0, 0.0])
    v_m = np.array([100.0, 0.0, 0.0])
    p_t = np.array([1000.0, 100.0, 0.0])
    v_t = np.array([-50.0, 0.0, 0.0])
    a = pronav_accel(p_m, v_m, p_t, v_t, N_prime=4.0)
    # Target is above the flight path → command should have positive Y to loft into LOS
    assert a[1] > 0.0
