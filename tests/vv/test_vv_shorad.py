"""Analytic SHORAD ballistic lead and geometric airburst P_k V&V benchmarks (SPEC §5.5, §8.1.4).

Verifies:
1. 3g (29.43 m/s^2) lateral jink over 3 s shell TOF yields ~132.4 m +- 0.5 m lead error
   and P_k < 1e-6.
2. Zero-maneuver straight flight matches analytic 1 - exp(-lambda).
3. MC airburst P_k with ballistic angular dispersion sigma_disp converges within 3-sigma
   of the exact closed-form Rayleigh tangent-plane integral.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cuas_sim.core.coords import G0
from cuas_sim.systems.shorad import (
    airburst_pk_analytic,
    ballistic_lead_point,
    simulate_airburst_mc,
)


@pytest.mark.vv
def test_vv_shorad_3g_jink_lead_error_and_miss() -> None:
    """3g (29.43 m/s^2) lateral jink over 3 s shell TOF yields ~132.4 m error and Pk < 1e-6."""
    gun_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    v_shell = 1000.0
    t_tof_target = 3.0
    v_t0 = np.array([40.0, 0.0, 0.0], dtype=np.float64)
    # Place target so linear constant-velocity intercept occurs at x=0, y=3000, z=0 => t_tof = 3.0 s
    p_t0 = np.array([-v_t0[0] * t_tof_target, v_shell * t_tof_target, 0.0], dtype=np.float64)

    p_lead, t_tof = ballistic_lead_point(p_t0, v_t0, gun_pos, shell_speed_mps=v_shell)
    assert t_tof == pytest.approx(3.0, abs=1e-6)
    assert np.allclose(p_lead, [0.0, 3000.0, 0.0], atol=1e-6)

    # Target executes a 3g (~29.43 m/s^2) lateral jink (+Z) over the 3 s shell flight time
    a_jink = np.array([0.0, 0.0, 3.0 * G0], dtype=np.float64)
    assert abs(float(np.linalg.norm(a_jink)) - 29.43) <= 0.02
    p_true_at_tof = p_t0 + v_t0 * t_tof + 0.5 * a_jink * (t_tof**2)

    lead_error_m = float(np.linalg.norm(p_true_at_tof - p_lead))
    assert abs(lead_error_m - 132.4) <= 0.5

    burst_axis = p_lead - gun_pos
    pk_analytic = airburst_pk_analytic(
        target_pos=p_true_at_tof,
        burst_pos=p_lead,
        burst_axis=burst_axis,
        n_sub=152,
        cone_radius_m=8.0,
        target_area_m2=0.30,
    )
    assert pk_analytic < 1e-6

    rng = np.random.default_rng(77)
    pk_mc = simulate_airburst_mc(
        target_pos=p_true_at_tof,
        burst_pos_nominal=p_lead,
        burst_axis=burst_axis,
        n_sub=152,
        cone_radius_m=8.0,
        target_area_m2=0.30,
        sigma_disp_rad=0.003,
        gun_pos=gun_pos,
        rng=rng,
        n_trials=2000,
    )
    assert pk_mc < 1e-6


@pytest.mark.vv
def test_vv_shorad_straight_flight_analytic_and_mc_convergence() -> None:
    """Zero-maneuver straight flight matches 1 - exp(-lambda) and MC matches Rayleigh integral."""
    gun_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p0 = np.array([-150.0, 1200.0, 200.0], dtype=np.float64)
    v0 = np.array([50.0, -15.0, 0.0], dtype=np.float64)
    v_shell = 1050.0

    p_lead, t_tof = ballistic_lead_point(p0, v0, gun_pos, shell_speed_mps=v_shell)
    p_true = p0 + v0 * t_tof
    assert np.allclose(p_true, p_lead, atol=1e-9)

    n_sub = 152
    r_cone = 6.0
    area = 0.25
    burst_axis = p_lead - gun_pos

    # Independent closed-form SPEC §5.5 formula: lambda = (N_sub / (pi * r_cone^2)) * A_proj
    expected_lam = (n_sub / (math.pi * (r_cone**2))) * area
    expected_pk = 1.0 - math.exp(-expected_lam)

    pk_analytic = airburst_pk_analytic(
        target_pos=p_true,
        burst_pos=p_lead,
        burst_axis=burst_axis,
        n_sub=n_sub,
        cone_radius_m=r_cone,
        target_area_m2=area,
    )
    assert pk_analytic == pytest.approx(expected_pk, rel=1e-12)

    # Zero-dispersion MC matches analytic identically
    rng = np.random.default_rng(1234)
    pk_mc_zero = simulate_airburst_mc(
        target_pos=p_true,
        burst_pos_nominal=p_lead,
        burst_axis=burst_axis,
        n_sub=n_sub,
        cone_radius_m=r_cone,
        target_area_m2=area,
        sigma_disp_rad=0.0,
        gun_pos=gun_pos,
        rng=rng,
        n_trials=100,
    )
    assert pk_mc_zero == pytest.approx(expected_pk, rel=1e-12)

    # Non-zero ballistic dispersion: tangent-plane Rayleigh capture probability * Pk_inside
    sigma_disp = 0.004
    r_slant = float(np.linalg.norm(p_lead - gun_pos))
    p_in_cone_analytic = 1.0 - math.exp(-(r_cone**2) / (2.0 * (r_slant * sigma_disp) ** 2))
    expected_mc_pk = p_in_cone_analytic * expected_pk

    n_trials = 20000
    pk_mc = simulate_airburst_mc(
        target_pos=p_true,
        burst_pos_nominal=p_lead,
        burst_axis=burst_axis,
        n_sub=n_sub,
        cone_radius_m=r_cone,
        target_area_m2=area,
        sigma_disp_rad=sigma_disp,
        gun_pos=gun_pos,
        rng=rng,
        n_trials=n_trials,
    )
    # Standard error of Bernoulli(p_in_cone) * pk_inside across n_trials
    se = expected_pk * math.sqrt(p_in_cone_analytic * (1.0 - p_in_cone_analytic) / n_trials)
    assert abs(pk_mc - expected_mc_pk) <= 3.0 * se
