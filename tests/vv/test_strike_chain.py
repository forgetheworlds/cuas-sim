"""Physics regression: full Red strike chain in the engine (terminal seeker lock → committed dive →
fuze/ground burst → Hopkinson-Cranz damage on a soft radar).  No Blue shooters, so the test isolates
the strike path that the first M1 DOE showed was broken (strikes orbited and never fuzed)."""

from __future__ import annotations

import pytest

from cuas_sim.command.schemas import ScenarioConfig
from cuas_sim.core.engine import SimEngine
from cuas_sim.io.metrics import episode_moes


def _engine_strike_scenario(policy="high_dive", platform="AIR_FIXED_WING", **pp):
    # Radar on the flat western flank; no Blue shooters → isolates the strike chain.
    base = {
        "name": "forced_strike",
        "duration_s": 70.0,
        "dt": 0.02,
        "master_seed": 3,
        "terrain": {"size_x_m": 8000, "size_y_m": 5000, "res_m": 80, "roughness_m": 5.0, "terrain_seed": 7},
        "blue": {
            "sites": [
                {
                    "name": "radar_w",
                    "x": 2000,
                    "y": 2500,
                    "role": "radar",
                    "vulnerability": "soft",
                    "unit_cost": 250000,
                    "mast_height_m": 6,
                }
            ],
            "dal_weights": {"radar_w": 1.0},
        },
        "red": {
            "platforms": [
                {
                    "name": "s1",
                    "platform": platform,
                    "x": 1000,
                    "y": 2500,
                    "z": 950 if platform == "AIR_FIXED_WING" else 700,
                    "speed_mps": 38 if platform == "AIR_FIXED_WING" else 25,
                    "role": "strike",
                    "warhead_mass_kg": 8 if platform == "AIR_FIXED_WING" else 2.0,
                    "bounding_radius_m": 0.9,
                    "unit_cost": 18000,
                    "alt_mode": "ASL" if policy == "high_dive" else "AGL",
                    "desired_alt_m": 950 if policy == "high_dive" else 50,
                    "policy": policy,
                    "policy_params": {"target_xy": [2000, 2500], **pp},
                }
            ]
        },
    }
    return ScenarioConfig.model_validate(base)


@pytest.mark.parametrize(
    "policy,platform,pp",
    [
        ("high_dive", "AIR_FIXED_WING", {"dive_pitch_rad": 0.5}),
        ("noe", "AIR_QUADCOPTER", {"agl_m": 50}),
    ],
)
def test_end_to_end_terminal_dive_destroys_soft_radar(policy, platform, pp):
    eng = SimEngine(_engine_strike_scenario(policy, platform, **pp))
    for _ in range(int(70.0 / 0.02)):
        eng.step()
        if not eng.state.alive[1]:
            break
    types = [e["type"] for e in eng.events]
    for t in ("RED_TERMINAL_LOCK", "TERMINAL_DIVE", "TERMINAL_ENVELOPE", "WARHEAD_DETONATION"):
        assert t in types, (t, types)
    m = episode_moes(eng.state, eng.events, eng.cfg)
    assert m["leaker_rate"] == 1.0
    assert m["dal_value_destroyed"] >= 0.5, [e for e in eng.events if "damage" in e]
