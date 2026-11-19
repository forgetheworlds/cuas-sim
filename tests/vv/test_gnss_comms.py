"""M1: GNSS drift accumulates under jam; Friis SNR decreases with range."""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import Team
from cuas_sim.core.state import WorldState
from cuas_sim.systems.comms_ew import CommsEWSystem, friis_snr


def test_friis_decreases_with_range():
    assert friis_snr(100) > friis_snr(1000) > friis_snr(10000)


def test_gnss_drift_under_jam():
    st = WorldState()
    j = st.allocate_slot()
    i = st.allocate_slot()
    st.allocated[:] = False
    st.allocated[j] = st.allocated[i] = True
    st.alive[j] = st.alive[i] = True
    st.team[j] = Team.BLUE
    st.team[i] = Team.RED
    st.pos[j] = (0, 0, 100)
    st.pos[i] = (200, 0, 100)
    st.nav_pos[i] = st.pos[i].copy()
    ew = CommsEWSystem()
    ew.jammer_ids = [j]
    ew.jam_bearing[j] = 0.0  # toward +X
    ew.jam_beam_half_rad = np.pi  # wide
    ew.jam_js_thresh = 0.01
    rng = np.random.Generator(np.random.PCG64(0))
    events = []
    for _ in range(100):
        ew.step(st, None, rng, events, 0.02)
    assert st.gnss_jammed[i]
    assert np.linalg.norm(ew.nav_drift[i]) > 0.1
    assert any(e["type"] == "GNSS_DRIFT_ACTIVE" for e in events)
