"""Forced-geometry regression for the Red strike → terminal dive → warhead → DAL damage path.

M1 DOE failure modes covered: (1) a same-tick interceptor kill clearing ``alive`` before the
warhead-vs-asset check; (2) "leaker" counted from easting overflight; (3) DAL limited to a
hardened bunker; (4) fixed-wing unable to dive (cruise sink-rate limiter) so strikes orbited the
target and never fuzed; (5) silent policy fallback.
"""

from __future__ import annotations

import numpy as np
import pytest

from cuas_sim.core.engine import SimEngine
from cuas_sim.core.enums import Mode, PlatformType, Role, Team
from cuas_sim.core.state import WorldState
from cuas_sim.io.metrics import episode_moes, loss_breakdown
from cuas_sim.systems.endgame import EndgameSystem, hopkinson_cranz_damage, hopkinson_cranz_Z


def _slot(
    st: WorldState,
    *,
    team,
    ptype,
    role,
    pos,
    vel=(0, 0, 0),
    warhead=0.0,
    br=1.0,
    vuln=0,
    cost=1.0,
    dal_w=0.0,
    mode=Mode.CRUISE,
):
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
    st.dal_weight[i] = dal_w
    st.mode[i] = mode
    return i


def _radar(st, pos=(0.0, 0.0, 50.0)):
    return _slot(
        st,
        team=Team.BLUE,
        ptype=PlatformType.STATIC,
        role=Role.RADAR_SITE,
        pos=pos,
        br=2.0,
        vuln=0,
        cost=250_000,
        dal_w=0.35,
    )


def test_contact_detonation_kills_soft_radar_even_if_ix_kills_same_tick():
    st = WorldState()
    radar = _radar(st)
    red = _slot(
        st,
        team=Team.RED,
        ptype=PlatformType.FIXED_WING,
        role=Role.STRIKE,
        pos=(0.0, 0.0, 51.0),
        vel=(10.0, 0.0, -40.0),
        warhead=8.0,
        br=0.9,
        cost=18_000,
        mode=Mode.TERMINAL_DIVE,
    )
    ix = _slot(
        st,
        team=Team.BLUE,
        ptype=PlatformType.INTERCEPTOR,
        role=Role.INTERCEPTOR,
        pos=(0.0, 0.5, 51.0),
        vel=(0.0, -50.0, 0.0),
        warhead=1.5,
        br=0.4,
        cost=25_000,
        mode=Mode.SEEKER,
    )
    prev = st.pos.copy()
    prev[red] = (-0.2, 0.0, 51.8)
    prev[ix] = (0.0, 1.5, 51.0)
    events: list[dict] = []
    EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
    hit = [e for e in events if e.get("entity_id") == radar and e.get("type") == "DIRECT_IMPACT"]
    assert hit and hit[0]["damage"] > 0.9
    assert not st.alive[radar]
    assert st.warhead_mass_kg[red] == 0.0 and not st.alive[red]


def test_hob_fuze_only_armed_in_terminal_dive():
    for mode, expect in ((Mode.CRUISE, False), (Mode.TERMINAL_DIVE, True)):
        st = WorldState()
        radar = _radar(st)
        red = _slot(
            st,
            team=Team.RED,
            ptype=PlatformType.FIXED_WING,
            role=Role.STRIKE,
            pos=(4.0, 0.0, 53.5),
            vel=(-40.0, 0.0, -20.0),
            warhead=8.0,
            br=0.9,
            cost=18_000,
            mode=mode,
        )
        prev = st.pos.copy()
        prev[red] = (4.8, 0.0, 53.9)
        events: list[dict] = []
        EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
        fired = any(e.get("type") == "PROX_DETONATE" and e.get("entity_id") == radar for e in events)
        assert fired is expect, (mode, events)
        if expect:
            assert st.hp[radar] < 0.5  # Z = (d - 2 m)/8^(1/3) ~ 1.3 → soft probit ~0.97


def test_glancing_pass_does_not_expend_warhead():
    st = WorldState()
    radar = _radar(st)
    red = _slot(
        st,
        team=Team.RED,
        ptype=PlatformType.FIXED_WING,
        role=Role.STRIKE,
        pos=(12.5, 0.0, 55.0),
        vel=(0.0, 30.0, 0.0),
        warhead=8.0,
        br=0.9,
        cost=18_000,
        mode=Mode.TERMINAL_DIVE,
    )
    prev = st.pos.copy()
    prev[red] = (12.5, -0.6, 55.0)
    events: list[dict] = []
    EndgameSystem().step(st, prev, 0.02, events, np.random.default_rng(0))
    assert float(st.warhead_mass_kg[red]) > 0 and bool(st.alive[red])
    assert float(st.hp[radar]) == 1.0


def test_ground_burst_damages_nearby_soft_asset_monotonic_in_range():
    dmgs = []
    for miss in (3.0, 8.0, 15.0, 40.0):
        st = WorldState()
        radar = _radar(st)
        red = _slot(
            st,
            team=Team.RED,
            ptype=PlatformType.FIXED_WING,
            role=Role.STRIKE,
            pos=(miss, 0.0, 50.0),
            warhead=8.0,
            cost=18_000,
            mode=Mode.TERMINAL_DIVE,
        )
        st.alive[red] = False  # platform step already killed it (CFIT)
        events = [{"t": 0.0, "type": "CFIT", "entity_id": red}]
        EndgameSystem().step(st, st.pos.copy(), 0.02, events, np.random.default_rng(0))
        dmgs.append(1.0 - float(st.hp[radar]))
        assert any(e.get("type") == "WARHEAD_DETONATION" and e.get("kind") == "GROUND_BURST" for e in events)
    assert dmgs[0] > dmgs[1] > dmgs[2] >= dmgs[3]
    assert dmgs[0] >= 0.5 and dmgs[3] == 0.0
    # hardened bunker needs much shorter range than a soft truck at equal Z
    z = hopkinson_cranz_Z(4.0, 8.0)
    assert hopkinson_cranz_damage(z, soft=True) > hopkinson_cranz_damage(z, soft=False)


def test_leaker_is_terminal_envelope_not_overflight():
    st = WorldState()
    dal = _slot(
        st,
        team=Team.BLUE,
        ptype=PlatformType.STATIC,
        role=Role.DEFENDED_ASSET,
        pos=(5200.0, 2500.0, 600.0),
        br=4.0,
        vuln=1,
        cost=500_000,
        dal_w=0.4,
    )
    red = _slot(
        st,
        team=Team.RED,
        ptype=PlatformType.FIXED_WING,
        role=Role.STRIKE,
        pos=(7000.0, 2500.0, 1000.0),
        warhead=8.0,
        cost=18_000,
    )

    class Cfg:
        pass

    assert episode_moes(st, [], Cfg())["leaker_rate"] == 0.0  # overflew far past the asset
    ev = [{"t": 30.0, "type": "TERMINAL_ENVELOPE", "entity_id": red, "asset_id": dal, "range_xy_m": 150.0}]
    assert episode_moes(st, ev, Cfg())["leaker_rate"] == 1.0


def test_dal_is_weighted_over_soft_and_hard_assets():
    st = WorldState()
    radar = _radar(st)
    _slot(
        st,
        team=Team.BLUE,
        ptype=PlatformType.STATIC,
        role=Role.DEFENDED_ASSET,
        pos=(500.0, 0.0, 50.0),
        br=4.0,
        vuln=1,
        cost=500_000,
        dal_w=0.4,
    )
    _slot(
        st,
        team=Team.BLUE,
        ptype=PlatformType.STATIC,
        role=Role.LAUNCHER_SITE,
        pos=(300.0, 0.0, 50.0),
        br=2.0,
        vuln=0,
        cost=180_000,
        dal_w=0.25,
    )
    st.alive[radar] = False
    st.hp[radar] = 0.0

    class Cfg:
        pass

    m = episode_moes(st, [], Cfg())
    assert m["dal_value_destroyed"] == pytest.approx(0.35 / 1.0, abs=1e-6)


def test_loss_breakdown_categories():
    ev = [
        {"t": 1.0, "type": "SHORAD_BURST", "entity_id": 1, "effector_id": 9, "pk": 0.5},
        {"t": 2.0, "type": "PROX_DETONATE", "entity_id": 2, "effector_id": 8, "pk": 0.3, "killed": False},
        {"t": 2.5, "type": "PROX_DETONATE", "entity_id": 2, "effector_id": 7, "pk": 0.9, "killed": True},
        {"t": 3.0, "type": "CFIT", "entity_id": 3},
        {"t": 3.5, "type": "TERMINAL_DIVE", "entity_id": 4},
        {"t": 4.0, "type": "CFIT", "entity_id": 4},
    ]
    lb = loss_breakdown(ev, {1, 2, 3, 4, 5}, alive_ids={5})
    assert lb == {"SHORAD": 1, "INTERCEPTOR": 1, "CFIT": 1, "ENERGY": 0, "WARHEAD_EXPENDED": 1, "SURVIVED": 1}


def test_unknown_policy_fails_loudly():
    from cuas_sim.command.schemas import ScenarioConfig

    cfg = ScenarioConfig.model_validate(
        {
            "terrain": {"size_x_m": 2000, "size_y_m": 2000, "res_m": 100},
            "red": {"platforms": [{"name": "s", "x": 0, "y": 0, "z": 900, "policy": "does_not_exist"}]},
        }
    )
    with pytest.raises(KeyError):
        SimEngine(cfg)
