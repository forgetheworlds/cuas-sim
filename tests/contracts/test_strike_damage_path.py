"""Regression: Red strike warhead must be able to damage DAL-weighted soft assets.

Covers the M1 failure mode where an interceptor (or death) in the same tick cleared
``alive`` before warhead-vs-asset evaluation, where only overflight counted as a leaker,
and where warheads expended on glancing ~12 m geometry with ~5% soft damage.
"""

from __future__ import annotations

import numpy as np

from cuas_sim.core.enums import Mode, PlatformType, Role, Team
from cuas_sim.core.state import WorldState
from cuas_sim.io.metrics import episode_moes, terminal_envelope_hit
from cuas_sim.systems.endgame import EndgameSystem, hopkinson_cranz_damage


def _slot(st: WorldState, *, team, ptype, role, pos, vel=(0, 0, 0), warhead=0.0, br=1.0, vuln=0, cost=1.0):
    i = st.allocate_slot()
    st.alive[i] = True
    st.hp[i] = 1.0
    st.energy[i] = 1.0
    st.team[i] = team
    st.platform_type[i] = ptype
    st.role[i] = role
    st.pos[i] = pos
    st.vel[i] = vel
    st.warhead_mass_kg[i] = warhead
    st.bounding_radius_m[i] = br
    st.vuln_class[i] = vuln
    st.unit_cost[i] = cost
    st.mode[i] = Mode.CRUISE
    return i


def test_warhead_damages_soft_radar_even_if_ix_kills_same_tick():
    """Same-tick interceptor prox must not suppress strike warhead vs soft DAL asset."""
    st = WorldState()
    radar = _slot(
        st, team=Team.BLUE, ptype=PlatformType.STATIC, role=Role.RADAR_SITE,
        pos=(100.0, 0.0, 50.0), br=2.0, vuln=0, cost=250_000,
    )
    red = _slot(
        st, team=Team.RED, ptype=PlatformType.FIXED_WING, role=Role.STRIKE,
        pos=(100.0, 0.0, 70.0), vel=(0.0, 0.0, -30.0), warhead=8.0, br=0.9, cost=18_000,
    )
    ix = _slot(
        st, team=Team.BLUE, ptype=PlatformType.INTERCEPTOR, role=Role.INTERCEPTOR,
        pos=(100.0, 2.0, 70.0), vel=(0.0, -50.0, 0.0), warhead=1.5, br=0.4, cost=25_000,
    )
    st.mode[ix] = Mode.SEEKER
    prev = st.pos.copy()
    prev[red] = (100.0, 0.0, 72.0)
    prev[ix] = (100.0, 3.5, 70.0)
    events: list[dict] = []
    EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
    assert float(st.hp[radar]) < 0.999 or not bool(st.alive[radar]), (
        f"soft radar undamaged hp={st.hp[radar]} events={events}"
    )
    assert any(
        e.get("type") in ("DIRECT_IMPACT", "PROX_DETONATE") and e.get("entity_id") == radar for e in events
    ) or any(e.get("type") == "ENTITY_DESTROYED" and e.get("entity_id") == radar for e in events)


def test_short_hob_yields_meaningful_soft_damage():
    """Forced short-HOB geometry must apply substantial soft-target damage (not ~5% glance)."""
    st = WorldState()
    radar = _slot(
        st, team=Team.BLUE, ptype=PlatformType.STATIC, role=Role.RADAR_SITE,
        pos=(0.0, 0.0, 50.0), br=2.0, vuln=0, cost=250_000,
    )
    red = _slot(
        st, team=Team.RED, ptype=PlatformType.FIXED_WING, role=Role.STRIKE,
        pos=(6.0, 0.0, 53.0), vel=(-40.0, 0.0, -5.0), warhead=8.0, br=0.9, cost=18_000,
    )
    prev = st.pos.copy()
    prev[red] = (7.5, 0.0, 54.0)
    events: list[dict] = []
    EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
    dmg_events = [e for e in events if e.get("entity_id") == radar and e.get("damage") is not None]
    assert dmg_events, f"no warhead event on radar: {events}"
    assert float(dmg_events[0]["damage"]) >= 0.35, dmg_events[0]
    assert float(st.hp[radar]) <= 0.65


def test_glancing_pass_does_not_expend_warhead():
    """~12 m horizontal pass must wait — not expend with ~5% soft damage."""
    st = WorldState()
    radar = _slot(
        st, team=Team.BLUE, ptype=PlatformType.STATIC, role=Role.RADAR_SITE,
        pos=(0.0, 0.0, 50.0), br=2.0, vuln=0, cost=250_000,
    )
    red = _slot(
        st, team=Team.RED, ptype=PlatformType.FIXED_WING, role=Role.STRIKE,
        pos=(12.5, 0.0, 55.0), vel=(0.0, 30.0, 0.0), warhead=8.0, br=0.9, cost=18_000,
    )
    prev = st.pos.copy()
    prev[red] = (12.5, -0.5, 55.0)
    events: list[dict] = []
    EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
    assert float(st.warhead_mass_kg[red]) > 0, "warhead expended on glancing geometry"
    assert bool(st.alive[red])
    assert float(st.hp[radar]) > 0.99


def test_leaker_is_terminal_envelope_not_overflight():
    st = WorldState()
    dal = _slot(
        st, team=Team.BLUE, ptype=PlatformType.STATIC, role=Role.DEFENDED_ASSET,
        pos=(5200.0, 2500.0, 600.0), br=4.0, vuln=1, cost=500_000,
    )
    red = _slot(
        st, team=Team.RED, ptype=PlatformType.FIXED_WING, role=Role.STRIKE,
        pos=(7000.0, 2500.0, 1000.0), warhead=8.0, cost=18_000,
    )
    assert not terminal_envelope_hit(st.pos[red], st.pos[dal], radius_m=200.0)

    class Cfg:
        pass

    m = episode_moes(st, [], Cfg())
    assert m["leaker_rate"] == 0.0
    st.pos[red] = (5200.0, 2500.0, 650.0)
    assert terminal_envelope_hit(st.pos[red], st.pos[dal], radius_m=200.0)
    m2 = episode_moes(st, [], Cfg())
    assert m2["leaker_rate"] == 1.0


def test_soft_probit_monotonic():
    zs = [1.0, 2.0, 4.0, 6.0, 10.0]
    ds = [hopkinson_cranz_damage(z, soft=True) for z in zs]
    assert all(ds[i] >= ds[i + 1] for i in range(len(ds) - 1))
