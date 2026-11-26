# M5 FOB Valley evaluation — base realism, passive defence, champion re-evaluation

> **Comparative evidence under the stated sensor, kinematic, doctrinal and damage-model assumptions — not proof.** All numbers below are conditional on the Model Validity Envelope (end of report) and on illustrative, engagement-level hardness / fire / repair parameters.

## A. CRN-paired DOE: simple base vs FOB Valley variants (n = 160 paired seeds per arm)

Raid: `scenarios/fob_m5.yaml` (10 airframes: 2 RF decoys, 4 fixed-wing 8 kg strikes, 4 quad 2 kg strikes vs C2, power, comms, POL, ASP, shelters and sensor sites), with a per-seed Red targeting error (N(0, 30 m) per axis, identical across arms). Every arm runs the same master seeds, so per-seed differences are paired (Common Random Numbers).

### A.1 Arm means (95 % CI: Student-t for continuous, Wilson for proportions)

| Metric | Simple base | FOB Valley | FOB, no occlusion | FOB + passive def. | FOB + passive + siting |
|---|---|---|---|---|---|
| Site-DAL destroyed (Blue static DAL sites only; comparable across arms) | 0.627 [0.596, 0.658] | 0.401 [0.372, 0.430] | 0.401 [0.372, 0.430] | 0.401 [0.372, 0.430] | 0.369 [0.342, 0.397] |
| DAL destroyed (arm's own DAL: sites ∪ weighted structures) | 0.627 [0.596, 0.658] | 0.127 [0.122, 0.133] | 0.127 [0.122, 0.132] | 0.111 [0.106, 0.116] | 0.106 [0.101, 0.111] |
| Strike leak fraction (site envelope) | 0.614 [0.595, 0.634] | 0.466 [0.445, 0.488] | 0.465 [0.444, 0.486] | 0.522 [0.501, 0.543] | 0.422 [0.401, 0.443] |
| Cost-exchange ratio (Blue losses + munitions) / Red cost | 8.001 [7.758, 8.244] | 16.073 [15.193, 16.953] | 16.159 [15.292, 17.026] | 14.787 [14.040, 15.534] | 14.365 [13.652, 15.077] |
| CER, Blue static sites + munitions only | 8.001 [7.758, 8.244] | 4.014 [3.811, 4.218] | 4.014 [3.811, 4.218] | 4.014 [3.811, 4.218] | 3.819 [3.625, 4.013] |
| Structure value destroyed [USD] | n/a | 1.23 M [1.14, 1.32] | 1.24 M [1.15, 1.33] | 1.10 M [1.02, 1.18] | 1.08 M [1.01, 1.15] |
| Restore base mission capability [h] | n/a | 1.045 [0.429, 1.661] | 1.157 [0.507, 1.806] | 0.508 [0.033, 0.983] | 0.486 [0.028, 0.944] |
| Restore airfield ops [h] | n/a | 0.745 [0.143, 1.348] | 0.857 [0.219, 1.495] | 0.408 [-0.059, 0.875] | 0.461 [0.005, 0.917] |
| P(≥1 leaker) — site envelope / warhead on a DAL site | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] |
| P(≥1 leaker) — any DAL object (sites ∪ structures) | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] | 1.000 [0.977, 1.000] |
| Mission kill: base power OFF (UPS exhausted) | n/a | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] |
| Mission kill: primary C2 lost (handover / alternate / lost) | n/a | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] |
| Mission kill: all C2 lost | n/a | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] | 0.000 [0.000, 0.023] |
| Mission kill: comms lost (tower + SATCOM) | n/a | 0.075 [0.043, 0.127] | 0.075 [0.043, 0.127] | 0.025 [0.010, 0.063] | 0.006 [0.001, 0.035] |
| mean # STRUCTURE_DESTROYED events | 0.00 | 2.23 | 2.25 | 2.14 | 2.16 |
| mean # FIRE_START events | 0.00 | 2.07 | 2.11 | 2.06 | 2.08 |
| mean # SECONDARY_DETONATION events | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mean # MAGAZINE_COOKOFF events | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mean # RED_DECOY_REJECTED events | 0.00 | 0.00 | 0.00 | 0.17 | 0.10 |
| mean # SHORAD_BURST events | 81.44 | 82.69 | 82.69 | 82.67 | 82.60 |
| mean # TRACK_CONFIRMED events | 96.39 | 127.10 | 127.66 | 137.57 | 141.64 |
| mean # decoys hit (damage > 5 %) | 0.00 | 0.00 | 0.00 | 0.08 | 0.11 |

### A.2 Paired differences (row arm − column arm; 95 % paired-t CI on per-seed differences)

| Contrast | dal_sites_destroyed | dal_value_destroyed | strike_leak_frac_sites | leaker_rate_sites | cer | mk_power | mk_c2_degraded | mk_comms_lost | structure_cost_lost | rec_base_mission_capability |
|---|---|---|---|---|---|---|---|---|---|---|
| FOB − simple | -0.226 [-0.266, -0.186] ** | -0.499 [-0.531, -0.468] ** | -0.148 [-0.176, -0.119] ** | +0.000 [+0.000, +0.000] | +8.072 [+7.167, +8.977] ** | n/a | n/a | n/a | n/a | n/a |
| occlusion on − off | -0.000 [-0.000, +0.000] | +0.000 [-0.002, +0.002] | +0.002 [-0.007, +0.010] | +0.000 [+0.000, +0.000] | -0.086 [-0.476, +0.305] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [-0.018, +0.018] | -0.01 M [-0.05, +0.03] | -0.112 [-0.457, +0.233] |
| passive − FOB | -0.000 [-0.000, +0.000] | -0.016 [-0.019, -0.014] ** | +0.055 [+0.037, +0.074] ** | +0.000 [+0.000, +0.000] | -1.286 [-2.135, -0.438] ** | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.050 [-0.088, -0.012] ** | -0.13 M [-0.22, -0.04] ** | -0.537 [-1.126, +0.052] |
| siting − passive | -0.032 [-0.061, -0.003] ** | -0.005 [-0.010, +0.001] | -0.100 [-0.129, -0.071] ** | +0.000 [+0.000, +0.000] | -0.422 [-1.310, +0.465] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.019 [-0.040, +0.002] | -0.02 M [-0.11, +0.06] | -0.022 [-0.407, +0.364] |
| passive+siting − FOB | -0.032 [-0.061, -0.003] ** | -0.021 [-0.026, -0.016] ** | -0.045 [-0.072, -0.017] ** | +0.000 [+0.000, +0.000] | -1.709 [-2.710, -0.707] ** | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.069 [-0.108, -0.029] ** | -0.15 M [-0.25, -0.05] ** | -0.559 [-1.145, +0.026] |

`**` = 95 % CI excludes 0.  Binary MOEs are differenced per seed (paired risk difference).

## A′. CRN-paired DOE — decap raid: simple base vs FOB Valley variants (n = 60 paired seeds per arm)

Same 10 airframes re-tasked onto C2 / power / comms (TOC ×2, generator B ×2, generator A, comms tower, SATCOM ×2) so that the mission-kill MOEs are exercised; same CRN design.

Raid: `scenarios/fob_m5.yaml` (10 airframes: 2 RF decoys, 4 fixed-wing 8 kg strikes, 4 quad 2 kg strikes vs C2, power, comms, POL, ASP, shelters and sensor sites), with a per-seed Red targeting error (N(0, 30 m) per axis, identical across arms). Every arm runs the same master seeds, so per-seed differences are paired (Common Random Numbers).

### A′.1 Arm means (95 % CI: Student-t for continuous, Wilson for proportions)

| Metric | Simple base | FOB Valley | FOB, no occlusion | FOB + passive def. | FOB + passive + siting |
|---|---|---|---|---|---|
| Site-DAL destroyed (Blue static DAL sites only; comparable across arms) | 0.412 [0.380, 0.444] | 0.009 [0.000, 0.017] | 0.009 [0.000, 0.017] | 0.000 [0.000, 0.000] | 0.002 [-0.002, 0.007] |
| DAL destroyed (arm's own DAL: sites ∪ weighted structures) | 0.412 [0.380, 0.444] | 0.092 [0.083, 0.101] | 0.094 [0.086, 0.102] | 0.034 [0.031, 0.038] | 0.035 [0.032, 0.039] |
| Strike leak fraction (site envelope) | 0.719 [0.684, 0.753] | 0.456 [0.422, 0.490] | 0.475 [0.439, 0.511] | 0.608 [0.571, 0.646] | 0.619 [0.591, 0.646] |
| Cost-exchange ratio (Blue losses + munitions) / Red cost | 6.546 [6.347, 6.746] | 41.402 [34.712, 48.092] | 42.399 [35.798, 48.999] | 18.876 [17.114, 20.638] | 18.659 [16.790, 20.529] |
| CER, Blue static sites + munitions only | 6.546 [6.347, 6.746] | 1.533 [1.324, 1.741] | 1.533 [1.324, 1.741] | 1.324 [1.298, 1.349] | 1.331 [1.219, 1.443] |
| Structure value destroyed [USD] | n/a | 4.07 M [3.39, 4.75] | 4.17 M [3.50, 4.84] | 1.79 M [1.61, 1.97] | 1.77 M [1.58, 1.96] |
| Restore base mission capability [h] | n/a | 2.933 [2.473, 3.394] | 2.960 [2.510, 3.411] | 2.333 [1.820, 2.847] | 2.467 [1.960, 2.973] |
| Restore airfield ops [h] | n/a | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| P(≥1 leaker) — site envelope / warhead on a DAL site | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] |
| P(≥1 leaker) — any DAL object (sites ∪ structures) | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] | 1.000 [0.940, 1.000] |
| Mission kill: base power OFF (UPS exhausted) | n/a | 0.117 [0.058, 0.222] | 0.083 [0.036, 0.181] | 0.000 [0.000, 0.060] | 0.000 [0.000, 0.060] |
| Mission kill: primary C2 lost (handover / alternate / lost) | n/a | 0.350 [0.242, 0.476] | 0.367 [0.256, 0.493] | 0.000 [0.000, 0.060] | 0.000 [0.000, 0.060] |
| Mission kill: all C2 lost | n/a | 0.000 [0.000, 0.060] | 0.000 [0.000, 0.060] | 0.000 [0.000, 0.060] | 0.000 [0.000, 0.060] |
| Mission kill: comms lost (tower + SATCOM) | n/a | 0.733 [0.610, 0.829] | 0.733 [0.610, 0.829] | 0.583 [0.457, 0.699] | 0.617 [0.490, 0.729] |
| mean # STRUCTURE_DESTROYED events | 0.00 | 3.50 | 3.55 | 2.22 | 2.23 |
| mean # FIRE_START events | 0.00 | 0.45 | 0.45 | 0.13 | 0.15 |
| mean # SECONDARY_DETONATION events | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mean # MAGAZINE_COOKOFF events | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mean # RED_DECOY_REJECTED events | 0.00 | 0.00 | 0.00 | 0.58 | 0.47 |
| mean # SHORAD_BURST events | 76.72 | 82.68 | 82.53 | 82.57 | 82.25 |
| mean # TRACK_CONFIRMED events | 90.72 | 138.27 | 137.88 | 179.95 | 173.12 |
| mean # decoys hit (damage > 5 %) | 0.00 | 0.00 | 0.00 | 0.45 | 0.48 |

### A′.2 Paired differences (row arm − column arm; 95 % paired-t CI on per-seed differences)

| Contrast | dal_sites_destroyed | dal_value_destroyed | strike_leak_frac_sites | leaker_rate_sites | cer | mk_power | mk_c2_degraded | mk_comms_lost | structure_cost_lost | rec_base_mission_capability |
|---|---|---|---|---|---|---|---|---|---|---|
| FOB − simple | -0.403 [-0.438, -0.369] ** | -0.320 [-0.353, -0.287] ** | -0.263 [-0.314, -0.211] ** | +0.000 [+0.000, +0.000] | +34.856 [+28.175, +41.536] ** | n/a | n/a | n/a | n/a | n/a |
| occlusion on − off | +0.000 [+0.000, +0.000] | -0.002 [-0.006, +0.002] | -0.019 [-0.035, -0.002] ** | +0.000 [+0.000, +0.000] | -0.997 [-4.799, +2.805] | +0.033 [-0.013, +0.080] | -0.017 [-0.092, +0.058] | +0.000 [+0.000, +0.000] | -0.10 M [-0.49, +0.29] | -0.027 [-0.065, +0.011] |
| passive − FOB | -0.009 [-0.017, -0.000] ** | -0.058 [-0.067, -0.049] ** | +0.152 [+0.117, +0.187] ** | +0.000 [+0.000, +0.000] | -22.526 [-29.364, -15.688] ** | -0.117 [-0.200, -0.033] ** | -0.350 [-0.474, -0.226] ** | -0.150 [-0.291, -0.009] ** | -2.28 M [-2.97, -1.58] ** | -0.600 [-1.165, -0.035] ** |
| siting − passive | +0.002 [-0.002, +0.007] | +0.001 [-0.002, +0.005] | +0.010 [-0.040, +0.061] | +0.000 [+0.000, +0.000] | -0.217 [-1.875, +1.442] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.033 [-0.083, +0.150] | -0.02 M [-0.19, +0.15] | +0.133 [-0.331, +0.598] |
| passive+siting − FOB | -0.007 [-0.014, +0.001] | -0.057 [-0.065, -0.048] ** | +0.163 [+0.113, +0.212] ** | +0.000 [+0.000, +0.000] | -22.743 [-29.262, -16.223] ** | -0.117 [-0.200, -0.033] ** | -0.350 [-0.474, -0.226] ** | -0.117 [-0.275, +0.042] | -2.30 M [-2.96, -1.64] ** | -0.467 [-1.100, +0.167] |

`**` = 95 % CI excludes 0.  Binary MOEs are differenced per seed (paired risk difference).

## B. M2 champion vs Gen-1 on a FOB scenario variant (n = 90 order×seed episodes per cell)

Blue orders: the three Tier-3 **Dev** orders (wcs / salvo / rails / epistemic / DAL weights unchanged), sites moved to the FOB positions of `fob_m5` (+ the FOB's organic base SHORAD), 200 s horizon (the base is ~1.5 km further east than the gauntlet base). Red plans resolve their class targets from noisy Tier-3 intel exactly as in the gauntlet. The sealed Held-Out suites / checksums / seeds are not used (`verify_manifest()` passes before every load).

M2 reference (sealed Tier-3 Held-Out): Gen-1 0.570 [0.518, 0.623], champion (gen06_add_fpv_quad_launcher) 0.692 [0.649, 0.734].

| Base | Gen-1 red_score | Champion red_score | Champion − Gen-1 (paired) | Δ red_score_sites (paired) | Δ site-DAL (paired) | Δ structure value lost (paired) |
|---|---|---|---|---|---|---|
| simple | 0.517 [0.482, 0.551] | 0.504 [0.472, 0.537] | -0.012 [-0.055, 0.031] | -0.012 [-0.055, 0.031] | 0.048 [0.012, 0.085] | +0.00 M [+0.00, +0.00] |
| fob | 0.299 [0.277, 0.320] | 0.272 [0.250, 0.295] | -0.026 [-0.049, -0.003] | -0.025 [-0.063, 0.012] | 0.038 [0.008, 0.068] | +0.09 M [+0.01, +0.18] |
| fob_passive | 0.298 [0.276, 0.319] | 0.272 [0.249, 0.294] | -0.026 [-0.048, -0.003] | -0.024 [-0.062, 0.014] | 0.038 [0.008, 0.068] | +0.08 M [-0.00, +0.16] |

Per Blue order (mean red_score, Gen-1 → champion):

- fob / t3_dev_a: 0.296 → 0.250
- fob / t3_dev_b: 0.272 → 0.297
- fob / t3_dev_c: 0.327 → 0.271
- fob_passive / t3_dev_a: 0.295 → 0.249
- fob_passive / t3_dev_b: 0.272 → 0.297
- fob_passive / t3_dev_c: 0.326 → 0.269
- simple / t3_dev_a: 0.555 → 0.542
- simple / t3_dev_b: 0.450 → 0.473
- simple / t3_dev_c: 0.544 → 0.498

## C. Structure masking and masking-aware sensor siting

Coverage = fraction of cells 0.3–5 km from the site (all azimuths) where a target at the given AGL is visible (terrain + structures/walls; the same `ViewshedGrid` the engine uses). Layout: FOB + passive posture. Siting searches ±150 m (25 m lattice, ≥ 6 m clear of every footprint, inside the berm) and a +4 m mast option (penalised 0.002 / m).

| Site | role | 30 m AGL: no structures → with structures → sited | 60 m AGL: same | moved to (x, y, mast) |
|---|---|---|---|---|
| radar_ridge | radar | 0.157 → 0.156 → 0.156 | 0.242 → 0.240 → 0.240 | (4200, 2500, 12 m) |
| shorad_valley | shorad | 0.132 → 0.131 → 0.131 | 0.181 → 0.181 → 0.181 | (3800, 2500, 3 m) |
| shorad_base | shorad | 0.573 → 0.475 → 0.584 | 0.609 → 0.525 → 0.636 | (5765, 2570, 7 m) |
| jammer | jammer | 0.592 → 0.591 → 0.607 | 0.628 → 0.628 → 0.639 | (5730, 2600, 14 m) |
| esm | esm | 0.583 → 0.579 → 0.604 | 0.609 → 0.609 → 0.630 | (5545, 2565, 14 m) |
| eo_ir | eo_ir | 0.501 → 0.501 → 0.546 | 0.556 → 0.556 → 0.605 | (5110, 2470, 8 m) |

## D. Performance (`sim bench`, single core, telemetry off, full horizon)

- **before**: Single-core bench: 85.0s episode, N≤64, telemetry OFF; Single-core wall mean over 3 seeds: 1.163s  →  73.1× real-time; Single-core bench: 200.0s episode, N≤64, telemetry OFF; Single-core wall mean over 3 seeds: 19.778s  →  10.1× real-time
- **after**: Single-core bench: 85.0s episode, capacity=auto, telemetry OFF; Single-core wall mean over 3 seeds: 1.152s  →  73.8× real-time; Single-core bench: 200.0s episode, capacity=auto, telemetry OFF; Single-core wall mean over 3 seeds: 13.650s  →  14.7× real-time

`before` = commit 2469525; `after` = this branch incl. merged main (m5-scale `capacity=auto` WorldState sizing) plus this branch's bit-identical hot-path changes (scalar bilinear DEM lookup, jammer-LOS-last, `math.sqrt` norms) on top of the extra M5 work (decoys, camo, structure-LOS seeker, site shielding). The FOB speed-up is therefore a combined effect; the simple base is unchanged within noise.

## Charts

![doe_arms.png](doe_arms.png)
![doe_paired_deltas.png](doe_paired_deltas.png)
![structure_damage.png](structure_damage.png)
![doe_arms_decap.png](doe_arms_decap.png)
![doe_paired_deltas_decap.png](doe_paired_deltas_decap.png)
![structure_damage_decap.png](structure_damage_decap.png)
![champion_vs_gen01_fob.png](champion_vs_gen01_fob.png)
![siting_coverage.png](siting_coverage.png)

## Key findings (read with the Validity Envelope)

1. **Installation realism matters a lot.** Against the same raid and CRN seeds, the FOB loses far fewer point DAL sites than the simple base (mixed raid: site-DAL −0.226 [−0.266, −0.186]; decap raid: −0.403 [−0.438, −0.369]). Structures soak up strikes that the simple base can only send to sensor/C2 sites. Total cost exchange gets much worse, though, because buildings, fuel and gensets now carry a price (mixed CER +8.1 [+7.2, +9.0]; decap +34.9 [+28.2, +41.5]).
2. **Structure masking is not first-order for this raid geometry.** Turning occlusion off changes almost nothing (all CIs include or sit next to 0). The main masking effect is static: SHORAD 30 m-AGL coverage drops 0.573 → 0.475, and masking-aware siting brings it back to 0.584. In the mixed raid, re-siting lowers site strike-leak by −0.100 [−0.129, −0.071] and site-DAL by −0.032 [−0.061, −0.003]. In the decap raid it shows no significant effect.
3. **Passive defense pays off where Red goes after C2, power and comms.** In the decap raid, camouflage, decoys, dispersal and hardening cut the primary-C2-loss probability by −0.35 [−0.47, −0.23] and base-power-off by −0.12 [−0.20, −0.03]. Structure losses fall by −2.28 M USD [−2.97, −1.58], CER by −22.5 [−29.4, −15.7] and recovery by −0.6 h [−1.17, −0.04], at a posture cost of 1.6 M USD. The trade-off is that site-envelope strike-leak rises (+0.15 decap, +0.055 mixed). Camouflaged structures are acquired later, so more strikes fly into the site envelope before they lock.
4. **The M2 champion's lead does not carry over to the FOB.** On the sealed Tier-3 Held-Out it beat Gen-1 (0.692 vs 0.570). On the FOB-variant Tier-3 Dev orders it shows no advantage on the simple base (−0.012 [−0.055, +0.031]) and is slightly *worse* on the FOB (−0.026 [−0.049, −0.003]), even though it still destroys more site-DAL (+0.038 [+0.008, +0.068]). Its edge was tuned to the gauntlet geometry and the absence of structures, so red-team champions should be re-evaluated whenever the base model changes.
5. **Saturated MOEs.** P(≥1 leaker) is 1.0 in every arm, and no magazine cook-offs occurred, so neither discriminates between arms here. Use the fractional and mission-kill MOEs instead.

## E. Audit of the M5 sim layer (commit 2469525): bugs fixed and realism gaps closed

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

## Model Validity Envelope

```
Model Validity Envelope (SPEC §8.4)
-----------------------------------
(1) 3-DOF point-mass + actuator/autopilot lag (no 6-DOF aero / stall / spin).
(2) Analytical 1/R^3 clutter + bounded grazing factor (no coherent two-ray rough-surface multipath).
(3) Analytical EO/IR & passive ESM (no computer-vision / pixel sensing).
(4) Discrete-time 50 Hz swept-segment CPA (no continuous-time event queue).
(5) DEM resolution vs. flight AGL caveat: parametric / 30 m tiles are coarse relative to 20–80 m AGL NOE.

Results are comparative evidence under these sensor, kinematic, and doctrinal assumptions —
not unqualified proof, and not "emergence from physics alone."
```

M5 additions to the envelope: (6) structures are oriented boxes, LOS occlusion is computed on the terrain grid (50 m) with bilinear lookup, so near-field (< ~100 m) shadows are smeared and destroyed structures keep occluding; (7) blast is Hopkinson-Cranz on box-surface distance with hardness-class probits and a height-weighted wall shadow (no reflection / channelling / fragments / structural response); (8) fires, cook-off, firefighting and repair times are illustrative engagement-level parameters; recovery hours are an analytic MOE, not simulated; (9) decoys / camouflage act only on the Red EO/IR terminal seeker (designated-object logic + recognition range), not on Red pre-mission intel, which is a fixed aim point ± N(0, 30 m).

