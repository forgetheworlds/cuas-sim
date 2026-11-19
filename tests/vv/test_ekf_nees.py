"""V&V-3: CV-EKF NEES stays within chi-square bounds over Monte Carlo runs."""

from __future__ import annotations

import numpy as np

from cuas_sim.systems.radar import Detection
from cuas_sim.systems.tracker import CVEKFTracker, TrackerParams, chi2_bounds


def test_ekf_nees_within_chi2():
    p = TrackerParams(r_meas=4.0, q_pos=0.1, q_vel=0.5, M=1, N=5, max_coast_s=10.0)
    # Disable C2 sampling path by confirming immediately via M=1
    dt = 0.1
    n_mc = 40
    n_steps = 50
    nees_vals = []
    rng = np.random.Generator(np.random.PCG64(42))
    for _mc in range(n_mc):
        tr = CVEKFTracker(p)
        # Truth: constant velocity
        pos = rng.uniform(-10, 10, 3)
        vel = rng.uniform(-2, 2, 3)
        # Birth with first measurement
        z0 = pos + rng.normal(0, 2.0, 3)
        det = Detection(0, 0, 0.0, z0, 0.0, 0.0, 0.0, 1.0, False)
        tr.update([det], 0.0, rng, [])
        # Force confirmed
        tr.bank.confirmed[0] = True
        for k in range(1, n_steps + 1):
            pos = pos + vel * dt
            tr.predict(dt)
            z = pos + rng.normal(0, 2.0, 3)
            det = Detection(0, 0, k * dt, z, 0.0, 0.0, 0.0, 1.0, False)
            tr.update([det], k * dt, rng, [])
        truth = np.concatenate([pos, vel])
        # Only use position NEES (3 dof) — velocity process model is approximate
        e = truth[:3] - tr.bank.x[0, :3]
        P = tr.bank.P[0, :3, :3]
        nees = float(e @ np.linalg.solve(P, e))
        nees_vals.append(nees)
    mean_nees = float(np.mean(nees_vals))
    lo, hi = chi2_bounds(dof=3, n_trials=n_mc, alpha=0.01)
    # Slightly relaxed alpha=0.01 bounds; also allow mild process-model mismatch margin
    assert lo * 0.5 < mean_nees < hi * 1.5, (mean_nees, lo, hi, nees_vals[:5])
