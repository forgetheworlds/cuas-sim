"""M4: CommandByNegation obeys the human cognitive delay and rewrites only the defense-order dict."""

from __future__ import annotations

from cuas_sim.command.negation import NegationProcessor
from cuas_sim.command.schemas import NegationOrder
from cuas_sim.core.enums import WCS
from cuas_sim.red_team.adaptive_blue import adapt_order


def test_engage_hold_waits_for_cognitive_delay_then_expires():
    n = NegationProcessor()
    n.reset(
        [NegationOrder(kind="ENGAGE_HOLD", payload={"duration_s": 5.0}, issue_t=10.0, cognitive_delay_s=8.0)]
    )
    base = {"wcs": int(WCS.WEAPONS_FREE), "max_salvo": 2}
    ev: list = []
    for t, want in (
        (10.0, WCS.WEAPONS_FREE),
        (17.9, WCS.WEAPONS_FREE),
        (18.0, WCS.WEAPONS_HOLD),
        (22.9, WCS.WEAPONS_HOLD),
        (23.0, WCS.WEAPONS_FREE),
    ):
        n.step(t, ev)
        assert n.order_for(t, base, "interceptor")["wcs"] == int(want)
    assert [e["type"] for e in ev] == ["NEGATION_EFFECTIVE"]
    assert base["wcs"] == int(WCS.WEAPONS_FREE)  # base order untouched


def test_layer_specific_wcs_salvo_emcon_ew():
    n = NegationProcessor()
    n.reset(
        [
            NegationOrder(
                kind="SET_WCS", payload={"wcs": 1, "layer": "shorad"}, issue_t=0.0, cognitive_delay_s=1.0
            ),
            NegationOrder(kind="SET_SALVO", payload={"max_salvo": 1}, issue_t=0.0, cognitive_delay_s=1.0),
            NegationOrder(
                kind="TOGGLE_RADAR_EMCON", payload={"duration_s": 3.0}, issue_t=0.0, cognitive_delay_s=2.0
            ),
            NegationOrder(
                kind="SHIFT_EW_SECTOR", payload={"bearing_rad": 2.0}, issue_t=0.0, cognitive_delay_s=1.0
            ),
        ]
    )
    n.step(2.5, [])
    base = {"wcs": 2, "max_salvo": 3}
    assert n.order_for(2.5, base, "shorad")["wcs"] == 1
    assert n.order_for(2.5, base, "interceptor")["wcs"] == 2
    assert n.order_for(2.5, base, "interceptor")["max_salvo"] == 1
    assert n.radar_is_dark(2.5) and not n.radar_is_dark(5.0)
    assert n.ew_bearing == 2.0


def test_no_orders_is_identity():
    n = NegationProcessor()
    n.reset([])
    base = {"wcs": 1}
    assert n.order_for(50.0, base, "shorad") is base


def test_adapt_order_keeps_sites_and_budget():
    order = {
        "name": "o",
        "wcs": 1,
        "max_salvo": 2,
        "interceptor_rails": 2,
        "sites": [
            {"name": "r", "role": "radar", "x": 4000.0, "y": 2500.0},
            {"name": "b", "role": "defended_asset", "x": 5200.0, "y": 2500.0},
        ],
    }
    p = {
        "radar_dx": 300.0,
        "radar_dy": -9000.0,
        "shorad_dx": 0,
        "shorad_dy": 0,
        "launcher_dx": 0,
        "launcher_dy": 0,
        "wcs": 2,
        "max_salvo": 3,
        "ew_bearing": 3.0,
        "hold_t": 5.0,
        "hold_dur": 0.5,
        "emcon_t": 1.0,
        "emcon_dur": 4.0,
    }
    o, neg = adapt_order(order, p)
    assert o["sites"][0]["x"] == 4300.0 and o["sites"][0]["y"] == 200.0  # clipped into the map
    assert o["sites"][1] == order["sites"][1] and o["interceptor_rails"] == 2
    assert [x.kind for x in neg] == ["SHIFT_EW_SECTOR", "TOGGLE_RADAR_EMCON"]  # hold < 1 s dropped
    assert order["sites"][0]["x"] == 4000.0
