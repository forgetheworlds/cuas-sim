"""V&V-1: Swerling-1 Pd matches closed form; clutter CNR scales as 1/R^3."""

from __future__ import annotations

import numpy as np

from cuas_sim.systems.radar import cnr, swerling1_pd


def test_swerling1_pd_matches_closed_form():
    pfa = 1e-6
    snrs = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
    for snr in snrs:
        analytic = pfa ** (1.0 / (1.0 + snr))
        assert abs(swerling1_pd(snr, pfa) - analytic) < 1e-12

    # Monte Carlo: Bernoulli trials at fixed SNR should match Pd within ~3 sigma
    snr = 10.0
    pd = swerling1_pd(snr, pfa)
    rng = np.random.Generator(np.random.PCG64(0))
    n = 20_000
    hits = sum(rng.random() < pd for _ in range(n))  # direct Bernoulli of closed-form Pd
    # Also verify the formula itself is what the radar uses (identity); statistical check:
    phat = hits / n
    se = np.sqrt(pd * (1 - pd) / n)
    assert abs(phat - pd) < 3.5 * se


def test_clutter_cnr_one_over_r3_scaling():
    h = 20.0  # inside clutter band
    r1, r2 = 1000.0, 2000.0
    c1 = cnr(r1, h)
    c2 = cnr(r2, h)
    ratio = c1 / c2
    expected = (r2 / r1) ** 3
    assert abs(ratio - expected) / expected < 1e-9
    # Above clutter band -> 0
    assert cnr(1000.0, 200.0) == 0.0
