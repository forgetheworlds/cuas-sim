# M5: base realism (FOB Valley installation layer)

Comparative evidence under the Model Validity Envelope (SPEC §8.4, printed by every bench/report). Not proof.

## What changed
- **Installation** `scenarios/bases/fob_valley.yaml`: 56 structures, each with footprint, height, hardness class, DAL weight and role:
  - Airfield: runway 09/27 (1400×30 m), taxiway, apron, 4 HAS, 2 hangars, ATC tower, fire station, 3 helipads.
  - POL: 6 tanks, fill stand, bund wall.
  - ASP: 3 earth-covered igloos (2000 kg NEW), office. Traverses and a berm separate it; Q-D to billets is at least 400 m (tested).
  - C2 / power / comms: TOC (T-walled), 45 m comms tower, SATCOM, 2 generator plants (HESCO), radar shelter.
  - Life support: 8 billets, DFAC, Role-2, water tower, 4 bunkers.
  - Logistics: motor-pool shop, vehicle park, 2 warehouses.
  - Force protection: 2 ECPs and 4 guard towers.
  - Site works: a perimeter berm with ECP gaps, HESCO and T-walls, perimeter/ASP/POL fences, 7 roads, and graded pads (best-fit plane, max grade 1.5%).
- **Simulation** (`systems/installation.py`):
  - Damage: Hopkinson-Cranz blast with hardness probits. Walls and berms mask blast (Z×1.6).
  - Line of sight: structures occlude viewsheds; the static-map module is fenced by its own import-linter contract.
  - Fire: fires burn, spread and radiate. Magazines can detonate sympathetically.
  - Services:
    - Power: ON → UPS → OFF, which takes EO/IR, ESM and the jammer offline.
    - C2: PRIMARY → HANDOVER → ALTERNATE (+1.0 s) → LOST, which holds interceptors.
    - Comms: PRIMARY → REROUTE → BACKUP (SATCOM, +0.8 s) → LOST, which drops the remote radar.
  - Red terminal seekers can lock onto structures. Combined DAL and CER include structure damage.
- **Opt-in**: `ScenarioConfig.installation` defaults to None. M0–M4 and the sealed gauntlet are **bit-identical**: logical hashes in `regress_before.json` equal `regress_final.json`, and the gauntlet MANIFEST verifies.
- **Viewer**:
  - Procedural instanced base with CC0 Poly Haven asphalt/concrete textures and a corrugated-iron normal map; runway, taxiway and helipad markings.
  - Damage tint and collapse, rubble, scorch marks, fire and smoke with fire light.
  - C2 view: outlines coloured by state, labels and a service-state readout.
  - Camera: `?cam=base[&focus=<name>]`.

## Results (fob_m5, 24 seeds)
- red_score 0.370 [0.344, 0.396]
- DAL 0.158 [0.143, 0.172]
- strike leak 0.849
- CER 16.0
- 3.0 fires/episode, 2.1 structures destroyed/episode, 0 secondary detonations

Recorded replay: seed 8 (the median-DAL seed). Paired with vs without installation (`fob_compare.txt`): red_score −0.404 [−0.514, −0.294]; strike leak +0.255; launcher loss +0.21 (n.s.). The two conditions are not equivalent missions, because Red aim points are structures, so this measures how much modelling the base matters, not a defence improvement.

## Bench
| | before | after |
|---|---|---|
| baseline_m0 single-core | 70.6× RT | 71.1× RT |
| baseline_m0 200-seed sweep | 36.8 s | 70.4 s* |
| baseline_m1 single-core | 39.4× RT | 29.5× RT* |
| baseline_m1 80-seed sweep | 23.7 s | 53.7 s* |
| fob_m5 single-core (new) | n/a | 8.6× RT* |

\*Measured while another worker's 8-process DOE saturated the box (load avg about 15 on 8 cores). The M0/M1 code path is bit-identical, and the only hot-path change there is a conservative endgame broad phase. Rerun `sim bench` on an idle box for clean numbers.

## Artifacts
- Clip: `fob_base_cinematic.mp4`. 1920×1080, 60 fps, yuv420p, 24 s (t = 114–138: comms tower loss, launcher kill, POL strike and fire). 0 console errors.
- Stills: `stills/fob_c2_overhead_t140.png`, `stills/fob_cine_pol_fire_t138.png`, `stills/fob_cine_toc_t30.png`, `fob_base_cinematic_t120.0.png`, `fob_base_cinematic_t136.0.png`.
