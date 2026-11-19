## E. Audit of the M5 sim layer (commit 1c6a326): bugs fixed and realism gaps closed

Bugs (all fixed on `m5-eval`, each covered by a V&V test in `tests/m5/test_m5_vv.py`):

1. **Re-ignition of burnt-out shells.** A structure whose fire went out could be re-ignited by a neighbour's spread
   roll (or a later hit) and burn again from full fuel, with fire damage and radiant heat repeating with no bound.
   Fixed with a `burnt_out` state: a structure burns at most once.
2. **Fire ignored construction class.** Self-burn and radiant heat took the same hp/s from every receiver, so a
   runway, a hardened aircraft shelter or an earth-covered igloo could be "burnt down". A magazine next to a fuel fire
   would cook off after ~170 s of radiant exposure and mass-detonate 2 t NEW. Fixed with a hardness-class fire
   susceptibility (earth-covered / pavement 0, hardened 0.05, medium 0.25, light 0.8, soft / tank 1). It scales burn,
   radiant damage and spread.
3. **Firefighting was frozen at ignition.** The halved fire duration was fixed when the fire started, so knocking
   out the fire station or water tower mid-fire had no effect. Now fuel is consumed at 2× while firefighting is
   functional, re-evaluated every tick (analytic test: knockout at 60 s → fire out at 180 s, not 120 s).
4. **Every destroyed magazine mass-detonated.** One functional kill on an earth-covered igloo (one 8 kg contact
   burst suffices) always released the full 2 t NEW. Now a magazine mass-detonates with P = `p_secondary` (hardness
   class; igloo 0.25, matching their design intent); otherwise it cooks off without a mass detonation (`MAGAZINE_COOKOFF`).
5. **Wall blast masking ignored structure height.** Any wall crossing the burst→centroid line multiplied Z by 1.6 for
   the whole structure, so a 45 m tower or a 14 m hangar behind a 2.5 m berm counted as fully shielded. Replaced with
   a height-weighted blast shadow: the fraction below the highest intervening wall top + 1 m takes Z × 1.6, and the
   rest takes the free-field load. Verified against the closed-form blend.
6. **Blue sites ignored the installation's walls.** HESCO revetments around the launcher and radar protected
   structures but not the Blue site they enclose. The same shadow model now applies to Blue static sites, with a
   nominal 3 m body height.
7. **The Red EO/IR seeker saw through buildings.** Terminal-lock LOS checked terrain only, so a target behind a hangar
   was acquirable. Added a 3D slab test against occluding boxes (the target's own box is excluded). It is cross-checked
   against the independent 2D-slab / similar-triangles viewshed occlusion to 1e-3 m on random geometry.
8. **Leaker and DAL were not comparable across bases.** With an installation, the terminal envelope includes every
   weighted structure: within 200 m of a 1.4 km runway edge counts as a leak. The DAL is also renormalised over
   ~1.4 extra weight units. Added `leaker_rate_sites`, `strike_leak_frac_sites`, `dal_sites_destroyed` and
   `cer_sites` (Blue static DAL sites only) for cross-base comparisons. The original MOEs are kept.

Checked and found correct (now regression-tested):
- Hopkinson-Cranz cube-root scaling invariance.
- Soft and hardened classes are identical to the endgame site probits.
- Strict hardness ordering soft ≥ tank ≥ light ≥ medium ≥ hardened ≥ earth-covered for all Z > 0.
- Viewshed occlusion never lowers the terrain mask.
- DAL union identity.
- Structure hp is monotone non-increasing and the dead stay dead (every tick of a 90 s episode).
- Determinism.
- Pre-M5 scenarios are bit-identical, and so are FOB logical hashes across the perf/ruff refactors.

Realism added (cheap, justified, all optional and off by default):
- Passive-defence posture overlay: camouflage (EO/IR acquisition range ×0.45), decoys of the high-value objects,
  dispersal (third generator plant, N+1), hardening (TOC overhead cover, bunkered gensets), and HESCO revetments.
- Decoy recognition inside 150 m (P = 0.5 per strike × decoy).
- Analytic post-strike recovery timeline (`recovery_h`: power, C2, comms, airfield ops, base mission capability).
- Mission-kill flags with first-loss times.
- Masking-aware sensor siting (`terrain/siting.py`).
- Structure-occlusion ablation switch (`occlusion: false`).
