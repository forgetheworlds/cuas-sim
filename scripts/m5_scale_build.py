"""Generate M5-scale saturation scenarios on the FOB Valley base (deterministic).

Mixed salvos in staggered waves from three axes: Shahed-136-class OWA (half high-cruise/steep-dive, half low
terrain-following), Gerbera-class radar-reflector decoys, RF and fiber-optic FPV waves launched from forward
positions, and (N >= 60) Lancet-class loitering munitions.  Blue = the fob_m5 layered defence under the
``osint_2026`` calibration.  Aim points are pre-mission intel on generic structure classes of the fictional FOB.

Usage: .venv/bin/python scripts/m5_scale_build.py   (writes scenarios/saturation_{30,60,120}.yaml, bench_*.yaml)
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((ROOT / "scenarios/fob_m5.yaml").read_text())

OWA_TARGETS = [(5450, 2600), (4200, 2500), (5250, 2480), (6305, 2455), (6440, 2830), (5340, 2560), (5720, 2700),
               (5505, 2650), (5640, 2520), (5600, 2400), (6140, 2330), (5260, 2330), (3800, 2500), (5990, 2720)]
FPV_TARGETS = [(5250, 2480), (5640, 2520), (3800, 2500), (5580, 2600), (4960, 2470), (5470, 2690), (4200, 2500),
               (5340, 2560)]
# Default raid-relative Blue sizing (explicit here so the scenario files document it; = DefenseScaling defaults)
DEFENSE_RATIO = {"interceptors_per_threat": 2.0, "count_decoys": True, "decoy_weight": 1.0,
                 "fpv_weight_interceptors": 0.0, "fpv_weight_guns": 1.0, "rails_per_launcher": 4,
                 "reloads_per_launcher": 5, "launcher_reload_s": 120.0, "gun_rounds_per_threat": 30.0,
                 "gun_ready_rounds": 252, "gun_reload_s": 300.0, "threats_per_jammer": 40.0,
                 "max_interceptors": 480, "max_launchers": 20, "max_guns": 16, "max_jammers": 4,
                 "site_center_xy": [5720.0, 2450.0], "site_radius_xy": [700.0, 340.0]}
AXES = [(150.0, 2500.0, 180.0), (600.0, 4850.0, 120.0), (600.0, 150.0, 240.0)]


def mix(n: int) -> dict:
    n_lm = max(0, round(0.05 * n)) if n >= 60 else 0
    n_owa = round(0.40 * n)
    n_dec = round(0.35 * n)
    return {"owa": n_owa, "decoy": n_dec, "fpv": n - n_owa - n_dec - n_lm, "lm": n_lm}


def build(n: int, seed: int = 11, duration: float = 300.0, name: str | None = None) -> dict:
    rng = np.random.default_rng(seed)
    m = mix(n)
    cfg = copy.deepcopy(BASE)
    cfg["name"] = name or f"saturation_{n}"
    cfg["duration_s"] = duration
    cfg["calibration"] = "osint_2026"
    # Blue sized to the raid (command/defense_scaling.py; defaults + sources in docs/CALIBRATION.md).  Set
    # ``mode: fixed`` (or ``sim run --set defense_scaling.mode=fixed``) for the fob_m5 laydown as written.
    cfg["defense_scaling"] = {"mode": "ratio", **DEFENSE_RATIO}
    cfg["red"] = {"budget": 1e9, "emcon": "silent", "platforms": []}
    P = cfg["red"]["platforms"]
    waves = [0.0, 40.0, 80.0]
    for k in range(m["owa"]):
        ax = AXES[k % 3]
        tx, ty = OWA_TARGETS[k % len(OWA_TARGETS)]
        high = k % 2 == 0
        y = ax[1] + rng.uniform(-400, 400)
        P.append({"name": f"owa{k:03d}", "airframe": "owa_shahed136", "x": ax[0], "y": float(np.clip(y, 100, 4900)),
                  "z": 2400.0 if high else 900.0, "launch_t": waves[k % 3] + float(rng.uniform(0, 20)),
                  "alt_mode": "ASL" if high else "AGL", "desired_alt_m": 2400.0 if high else 120.0,
                  "policy": "cand_strike",
                  "policy_params": {"target_xy": [tx, ty], "profile": "high" if high else "low",
                                    "alt": 2400.0 if high else 120.0,
                                    "approach_az_deg": float(ax[2] + rng.uniform(-40, 40)),
                                    "dogleg_y": float(rng.uniform(-600, 600)), "dive_commit_rad": 1.0,
                                    "ip_dist_m": 1500.0}})
    for k in range(m["decoy"]):
        ax = AXES[(k + 1) % 3]
        y = ax[1] + rng.uniform(-500, 500)
        alt = float(rng.uniform(1500, 2400))
        P.append({"name": f"dec{k:03d}", "airframe": "decoy_gerbera", "x": ax[0], "y": float(np.clip(y, 100, 4900)),
                  "z": alt, "launch_t": max(0.0, waves[k % 3] - 10.0 + float(rng.uniform(0, 20))),
                  "desired_alt_m": alt, "policy": "cand_decoy",
                  "policy_params": {"target_xy": [5600.0, 2550.0], "alt": alt,
                                    "lateral_m": float(rng.uniform(-700, 700)),
                                    "standoff_m": float(rng.uniform(-300, 500))}})
    for k in range(m["fpv"]):
        fiber = k % 3 == 2
        tx, ty = FPV_TARGETS[k % len(FPV_TARGETS)]
        gx, gy = float(2300.0 + rng.uniform(-200, 200)), float(2500.0 + rng.uniform(-1500, 1500))
        P.append({"name": f"fpv{k:03d}", "airframe": "fpv_fiber" if fiber else "fpv_rf", "x": gx, "y": gy,
                  "z": 740.0, "alt_mode": "AGL", "desired_alt_m": 40.0, "gcs_xy": [gx, gy],
                  "launch_t": 60.0 + 20.0 * (k // 6) + float(rng.uniform(0, 5)), "policy": "cand_strike",
                  "policy_params": {"target_xy": [tx, ty], "profile": "low", "alt": 40.0,
                                    "approach_az_deg": float(rng.uniform(140, 220)),
                                    "dogleg_y": float(rng.uniform(-500, 500))}})
    for k in range(m["lm"]):
        tx, ty = FPV_TARGETS[(k + 3) % len(FPV_TARGETS)]
        P.append({"name": f"lm{k:03d}", "airframe": "lm_lancet3", "x": 1000.0,
                  "y": float(2500.0 + rng.uniform(-1800, 1800)), "z": 1500.0, "desired_alt_m": 1500.0,
                  "launch_t": 30.0 + 15.0 * k, "policy": "cand_strike",
                  "policy_params": {"target_xy": [tx, ty], "profile": "high", "alt": 1500.0,
                                    "approach_az_deg": float(rng.uniform(150, 210)), "dive_commit_rad": 0.9}})
    return cfg


def main() -> None:
    for n in (30, 60, 120):
        (ROOT / f"scenarios/saturation_{n}.yaml").write_text(
            f"# generated by scripts/m5_scale_build.py (mix {mix(n)})\n" + yaml.safe_dump(build(n), sort_keys=False))
    for tot in (64, 128, 256):  # bench: total slots (8 sites + 4 interceptors + Red)
        c = build(tot - 12, name=f"bench_{tot}")
        c["capacity"] = tot
        c["defense_scaling"] = {"mode": "fixed"}  # bench measures the kernel at a fixed slot count
        (ROOT / f"scenarios/bench_{tot}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print("wrote saturation_{30,60,120}.yaml, bench_{64,128,256}.yaml")


if __name__ == "__main__":
    main()
