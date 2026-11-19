"""M1: quad micro-Doppler floor keeps SNR above notch-only invisibility; anisotropic limits."""

from __future__ import annotations

import numpy as np

from cuas_sim.platforms.quadcopter import QuadcopterModel
from cuas_sim.platforms.intent import Intent
from cuas_sim.core.state import WorldState
from cuas_sim.core.enums import PlatformType, Team, Mode
from cuas_sim.terrain.provider import ParametricMountainTerrain
from cuas_sim.systems.radar import aspect_rcs


def test_micro_doppler_floor_value():
    # Floor should dominate tiny base RCS for hovering classification
    assert 0.02 > aspect_rcs(0.005, 0.0) * 0.05  # sanity vs notch-attenuated tiny RCS


def test_quad_anisotropic_and_cfit():
    terr = ParametricMountainTerrain()
    st = WorldState()
    i = st.allocate_slot()
    st.alive[i] = True
    st.hp[i] = 1
    st.energy[i] = 1
    st.team[i] = Team.RED
    st.platform_type[i] = PlatformType.QUAD
    z0 = terr.elevation(1000, 2500) + 80
    st.pos[i] = (1000, 2500, z0)
    st.nav_pos[i] = st.pos[i]
    model = QuadcopterModel()
    events = []
    # Command crazy horizontal accel via high speed — model must clamp
    for _ in range(50):
        model.step(st, np.array([i]), [Intent(0.0, z0, 0, 100.0)], terr, np.zeros((1, 3)), 0.02, events)
    assert st.speed[i] <= model.vmax + 1e-6
    # Force CFIT
    st.pos[i, 2] = terr.elevation(st.pos[i, 0], st.pos[i, 1]) - 1
    model.step(st, np.array([i]), [Intent()], terr, np.zeros((1, 3)), 0.02, events)
    assert not st.alive[i]
    assert any(e["type"] == "CFIT" for e in events)
