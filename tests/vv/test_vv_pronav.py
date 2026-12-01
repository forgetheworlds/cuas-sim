"""Analytic Zarchan ProNav autopilot-lag V&V benchmark (SPEC §8.1.2).

Cross-checks:
1. Linear single-lag homing loop integrated with scipy.integrate.solve_ivp (rtol=1e-10)
   against closed-form zero-lag acceleration profile n_c/n_T = N'/(N'-2)*(1-(1-t/t_F)^{N'-2})
   and against Zarchan's single-time-constant closed-form miss curves for N' in {3, 4, 5}.
2. 3D simulation kernel (`step_interceptor_ideal_kernel` + `pn_accel`, gravity/drag off,
   constant speed) against the reference over N' in {3, 4, 5} and t_F/tau in {1..6}
   within max(0.25 m, 15%).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cuas_sim.platforms.interceptor import step_interceptor_ideal_kernel
from cuas_sim.systems.endgame import swept_segment_cpa
from cuas_sim.systems.guidance import pn_accel


def _zarchan_closed_form_miss(n_prime: int, x: float, n_t: float, tau: float) -> float:
    """Zarchan Ch. 6 generalized Laguerre single-lag step-target miss distance."""
    scale = n_t * (tau**2) * math.exp(-x)
    if n_prime == 3:
        return scale * (0.5 * x**2)
    if n_prime == 4:
        return scale * (0.5 * x**2 - (x**3) / 6.0)
    if n_prime == 5:
        return scale * (0.5 * x**2 - (x**3) / 3.0 + (x**4) / 24.0)
    raise ValueError(f"Unsupported N': {n_prime}")


def _solve_linear_homing_ivp(
    n_prime: int,
    t_f: float,
    tau: float,
    n_t: float,
    t_eval: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Integrate linearized ProNav homing loop with scipy.integrate.solve_ivp (rtol=1e-10)."""

    def rhs_zero_lag(t: float, s: np.ndarray) -> list[float]:
        y, y_dot = float(s[0]), float(s[1])
        t_go = max(t_f - t, 1e-8)
        n_c = n_prime * (y + y_dot * t_go) / (t_go * t_go)
        return [y_dot, n_t - n_c]

    def rhs_single_lag(t: float, s: np.ndarray) -> list[float]:
        y, y_dot, n_l = float(s[0]), float(s[1]), float(s[2])
        t_go = max(t_f - t, 1e-8)
        n_c = n_prime * (y + y_dot * t_go) / (t_go * t_go)
        return [y_dot, n_t - n_l, (n_c - n_l) / tau]

    t_end = t_f - 1e-8
    if tau <= 0.0:
        sol = solve_ivp(
            rhs_zero_lag,
            (0.0, t_end),
            [0.0, 0.0],
            rtol=1e-10,
            atol=1e-12,
            dense_output=t_eval is not None,
        )
        assert sol.success
        miss_end = float(sol.y[0, -1])
        if t_eval is None:
            return miss_end, None
        y_eval = sol.sol(t_eval)
        t_go_arr = np.maximum(t_f - t_eval, 1e-8)
        n_c_arr = n_prime * (y_eval[0] + y_eval[1] * t_go_arr) / (t_go_arr**2)
        return miss_end, n_c_arr

    sol = solve_ivp(
        rhs_single_lag,
        (0.0, t_end),
        [0.0, 0.0, 0.0],
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    assert sol.success
    return float(sol.y[0, -1]), None


def _run_3d_ideal_pronav(
    n_prime: float,
    t_f: float,
    tau_ap: float,
    n_t: float = 30.0,
    v_m: float = 400.0,
    dt: float = 0.02,
) -> float:
    """Run 3D simulation kernel (`step_interceptor_ideal_kernel` + `pn_accel`) to CPA."""
    p_m = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    v_m_vec = np.array([v_m, 0.0, 0.0], dtype=np.float64)
    lat_accel = np.zeros(3, dtype=np.float64)

    p_t = np.array([v_m * t_f, 0.0, 0.0], dtype=np.float64)
    v_t = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    a_t = np.array([0.0, n_t, 0.0], dtype=np.float64)

    min_d = float("inf")
    n_steps = int(math.ceil((t_f + 0.5) / dt))
    for _ in range(n_steps):
        p_m_prev = p_m.copy()
        p_t_prev = p_t.copy()

        a_cmd = pn_accel(p_t - p_m, v_t - v_m_vec, n_prime=n_prime)
        p_m, v_m_vec, lat_accel = step_interceptor_ideal_kernel(
            pos=p_m,
            vel=v_m_vec,
            lat_accel=lat_accel,
            accel_cmd=a_cmd,
            speed=v_m,
            tau_ap=tau_ap,
            dt=dt,
        )
        p_t = p_t + v_t * dt + 0.5 * a_t * (dt * dt)
        v_t = v_t + a_t * dt

        d_cpa, _, _ = swept_segment_cpa(p_m_prev, p_m, p_t_prev, p_t, dt)
        if d_cpa < min_d:
            min_d = d_cpa
        if float(np.dot(p_t - p_m, v_t - v_m_vec)) > 0.0:
            break
    return min_d


@pytest.mark.vv
@pytest.mark.parametrize("n_prime", [3, 4, 5])
def test_vv_zero_lag_acceleration_profile(n_prime: int) -> None:
    """Zero-lag solve_ivp matches closed-form n_c/n_T = N'/(N'-2)*(1-(1-t/t_F)^{N'-2})."""
    t_f = 3.0
    n_t = 20.0
    t_grid = np.linspace(0.05, 0.95 * t_f, 25)
    miss, n_c_num = _solve_linear_homing_ivp(n_prime, t_f, tau=0.0, n_t=n_t, t_eval=t_grid)
    assert n_c_num is not None
    ratio_analytic = (n_prime / (n_prime - 2.0)) * (1.0 - (1.0 - t_grid / t_f) ** (n_prime - 2.0))
    assert np.allclose(n_c_num / n_t, ratio_analytic, rtol=1e-6, atol=1e-6)
    assert abs(miss) < 1e-6


@pytest.mark.vv
@pytest.mark.parametrize("n_prime", [3, 4, 5])
@pytest.mark.parametrize("tf_over_tau", [1, 2, 3, 4, 5, 6])
def test_vv_single_lag_pronav_3d_kernel_vs_zarchan(n_prime: int, tf_over_tau: int) -> None:
    """Validate 3D ideal ProNav kernel against solve_ivp and Zarchan closed-form curves."""
    tau = 0.5
    n_t = 30.0
    t_f = tf_over_tau * tau

    miss_ivp, _ = _solve_linear_homing_ivp(n_prime, t_f, tau=tau, n_t=n_t)
    miss_cf = _zarchan_closed_form_miss(n_prime, float(tf_over_tau), n_t=n_t, tau=tau)
    assert abs(miss_ivp - miss_cf) <= 1e-4

    miss_3d = _run_3d_ideal_pronav(n_prime=float(n_prime), t_f=t_f, tau_ap=tau, n_t=n_t, dt=0.02)
    ref_mag = abs(miss_ivp)
    tol = max(0.25, 0.15 * ref_mag)
    assert abs(miss_3d - ref_mag) <= tol
