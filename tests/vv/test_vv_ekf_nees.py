"""Analytic Constant-Velocity EKF Consistency (NEES) V&V benchmark (SPEC §8.1.3).

Runs a 50-trial Monte Carlo simulation with Constant-Velocity ground-truth dynamics,
matched process noise covariance Q, and noisy spherical radar measurements [r, az, el].
Verifies:
1. Ensemble-averaged NEES stays inside two-sided 95% chi^2_{6*50}/50 bounds for >= 90% of steps.
2. Covariance matrices P remain symmetric positive-definite throughout all runs and steps.
3. CvEkfTracker.reset() cleanly zeros all internal track slots and state.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import chi2

from cuas_sim.systems.radar import RadarPlot
from cuas_sim.systems.tracker import CvEkfTracker, spherical_to_cartesian_cov


@pytest.mark.vv
def test_vv_ekf_nees_chi2_consistency() -> None:
    """50-run Monte Carlo NEES consistency with matched Q and spherical measurements."""
    rng = np.random.default_rng(20261119)
    n_mc = 50
    n_steps = 60
    dt = 0.5
    sigma_a = 1.5
    sensor_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    sigma_r = 4.0
    sigma_az = 0.004
    sigma_el = 0.004
    r_sph = np.diag([sigma_r**2, sigma_az**2, sigma_el**2])

    # Independent CWNA F and Q construction from textbook formulas
    f_mat = np.eye(6, dtype=np.float64)
    f_mat[0, 3] = dt
    f_mat[1, 4] = dt
    f_mat[2, 5] = dt

    q_mat = np.zeros((6, 6), dtype=np.float64)
    q_var = sigma_a * sigma_a
    for axis in range(3):
        q_mat[axis, axis] = (dt**3) / 3.0 * q_var
        q_mat[axis, axis + 3] = 0.5 * (dt**2) * q_var
        q_mat[axis + 3, axis] = 0.5 * (dt**2) * q_var
        q_mat[axis + 3, axis + 3] = dt * q_var
    chol_q = np.linalg.cholesky(q_mat)

    x_init_mean = np.array([1800.0, -900.0, 450.0, -35.0, 12.0, -2.0], dtype=np.float64)
    p0 = np.diag([15.0**2, 15.0**2, 15.0**2, 5.0**2, 5.0**2, 5.0**2])
    chol_p0 = np.linalg.cholesky(p0)

    nees_history = np.zeros((n_mc, n_steps), dtype=np.float64)
    tracker = CvEkfTracker(max_tracks=n_mc, sigma_a=sigma_a, process_noise_model="cwna")

    x_true = np.empty((n_mc, 6), dtype=np.float64)
    slots = np.empty(n_mc, dtype=np.int32)
    for i in range(n_mc):
        x0_t = x_init_mean + chol_p0 @ rng.standard_normal(6)
        x_true[i] = x0_t
        # Tracker initialized at mean with matched covariance P0
        slots[i] = tracker.initiate_track(x0=x_init_mean.copy(), p0=p0.copy(), t=0.0)
        assert slots[i] == i

    for k in range(n_steps):
        # Advance truth and predict filter
        w_proc = (chol_q @ rng.standard_normal((6, n_mc))).T
        x_true = x_true @ f_mat.T + w_proc
        tracker.predict(dt)

        # Generate noisy spherical measurements [r, az, el]
        d = x_true[:, :3] - sensor_pos[None, :]
        horiz = np.hypot(d[:, 0], d[:, 1])
        r_true = np.linalg.norm(d, axis=-1)
        az_true = np.arctan2(d[:, 1], d[:, 0])
        el_true = np.arctan2(d[:, 2], np.maximum(horiz, 1e-6))
        z_true = np.stack([r_true, az_true, el_true], axis=-1)
        noise = rng.normal(0.0, [sigma_r, sigma_az, sigma_el], size=(n_mc, 3))
        z_meas = z_true + noise

        tracker.update_tracks_batch(
            slots=slots,
            z=z_meas,
            r_mat=r_sph,
            sensor_pos=sensor_pos,
            meas_space="spherical",
            t=(k + 1) * dt,
        )

        for i in range(n_mc):
            p_i = tracker.P[slots[i]]
            assert np.allclose(p_i, p_i.T, atol=1e-10)
            eigvals = np.linalg.eigvalsh(p_i)
            assert float(np.min(eigvals)) > 0.0

            err = x_true[i] - tracker.x[slots[i]]
            nees_history[i, k] = float(err @ np.linalg.solve(p_i, err))

    # Two-sided 95% chi^2 acceptance interval for 6*N DOF divided by N
    mean_nees = np.mean(nees_history, axis=0)
    dof = 6 * n_mc
    lower = float(chi2.ppf(0.025, df=dof)) / n_mc
    upper = float(chi2.ppf(0.975, df=dof)) / n_mc

    in_bounds = (mean_nees >= lower) & (mean_nees <= upper)
    pass_frac = float(np.mean(in_bounds))
    assert pass_frac >= 0.90, (
        f"NEES in-bounds fraction {pass_frac:.2f} < 0.90; "
        f"bounds=[{lower:.3f}, {upper:.3f}], mean={float(np.mean(mean_nees)):.3f}"
    )

    # Verify reset() deterministically clears all active tracks and covariances
    tracker.reset()
    assert tracker.num_active == 0
    assert not np.any(tracker.active)
    assert np.all(tracker.P == 0.0)
    assert math.isfinite(float(np.mean(mean_nees)))


@pytest.mark.vv
def test_ekf_zenith_pole_and_submicron_rho_positive_definite() -> None:
    """Covariance remains symmetric PD at el=±pi/2 and sub-micron rho=7e-7."""
    r_sph = np.diag([12.0**2, 0.012**2, 0.015**2])
    for el_pole in (0.5 * math.pi, -0.5 * math.pi):
        cov_pole = spherical_to_cartesian_cov(500.0, 0.3, el_pole, r_sph)
        assert np.all(np.isfinite(cov_pole))
        assert np.allclose(cov_pole, cov_pole.T, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(cov_pole))) > 0.0

    # Sub-micron horizontal offset rho = sqrt(2) * 5e-7 ~ 7.07e-7 m
    s = np.array([0.0, 0.0, 8.0], dtype=np.float64)
    dx, dy, dz = 5e-7, 5e-7, 500.0
    for el_meas, az_offset in ((0.499 * math.pi, 0.0), (0.5 * math.pi, 0.4)):
        tr = CvEkfTracker(max_tracks=8, m_confirm=2, n_window=3)
        for k in range(3):
            p = RadarPlot(
                t=0.5 * k,
                sensor_slot=0,
                sensor_pos=s,
                range_m=math.sqrt(dx * dx + dy * dy + dz * dz),
                az_rad=math.atan2(dy, dx) + az_offset,
                el_rad=el_meas,
                vr_mps=0.0,
                sigma_r_m=12.0,
                sigma_az_rad=0.012,
                sigma_el_rad=0.015,
                pos_enu=s + np.array([dx, dy, dz], dtype=np.float64),
                snr=100.0,
                rcs_est_m2=0.1,
            )
            tr.step_scan(0.5 * k, [p])
            assert tr.num_active == 1
            p_mat = tr.P[0]
            assert np.all(np.isfinite(p_mat))
            assert np.all(np.isfinite(tr.x[0]))
            assert np.allclose(p_mat, p_mat.T, atol=1e-10)
            assert float(np.min(np.linalg.eigvalsh(p_mat))) > 0.0
