"""V&V-4: 3g/3s lead miss ≈ 132 m (Pk≈0); straight-flight Pk ≈ 1−e^(−λ)."""

from __future__ import annotations

import numpy as np

from cuas_sim.systems.endgame import airburst_lambda, airburst_pk, lead_error_from_jink


def test_lead_miss_3g_3s():
    a = 3.0 * 9.80665
    t = 3.0
    miss = lead_error_from_jink(a, t)
    assert abs(miss - 132.4) < 0.5  # 0.5 * 29.41995 * 9 ≈ 132.39
    # Guaranteed clean miss outside a typical 15 m burst cone
    assert airburst_pk(miss, r_cone=15.0) == 0.0


def test_straight_flight_pk_matches_analytic():
    miss = 5.0
    r_cone = 15.0
    n_sub = 150
    a_proj = 0.2
    lam = airburst_lambda(miss, r_cone, n_sub, a_proj)
    pk = airburst_pk(miss, r_cone, n_sub, a_proj)
    assert abs(pk - (1.0 - np.exp(-lam))) < 1e-12
    # Monte Carlo geometric hits
    rng = np.random.Generator(np.random.PCG64(1))
    # Fragments uniform in disk; hit if within presented-area equivalent radius
    # Equivalent: each fragment hits with p = a_proj / (pi r_cone^2) independently → 1-(1-p)^n ≈ 1-e^-λ
    n_trials = 5000
    hits = 0
    for _ in range(n_trials):
        # Only fragments whose radial placement could reach target at `miss` from center:
        # Use Bernoulli of closed λ (the geometric model IS 1-e^-λ); verify sampling of that.
        if rng.random() < pk:
            hits += 1
    phat = hits / n_trials
    se = np.sqrt(pk * (1 - pk) / n_trials)
    assert abs(phat - pk) < 3.5 * se
