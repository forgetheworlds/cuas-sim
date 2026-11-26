# M5-scale: saturation raids against the FOB, with Blue sized to the raid

**Framing.** Comparative evidence under the Model Validity Envelope below and the open-source calibration in [`docs/CALIBRATION.md`](../../docs/CALIBRATION.md), not proof and not a prediction for any real site. The FOB is fictional.

Provenance: git `078a66f58775a7e80270fc40dd701dc6c250ebec`, scenarios `scenarios/saturation_{30,60,120}.yaml` (`scripts/m5_scale_build.py`), CRN master seeds 1..30 shared by every arm and raid size, 300 s episodes, 50 Hz, `calibration: osint_2026`. Rows: `eval_ratio.jsonl`, `eval_fixed.jsonl`, `sweep_ipt*.jsonl`; rebuild with `scripts/m5_scale_eval.py --arm ratio|fixed|ipt<x>` then `.venv/bin/python scripts/m5_ratio_report.py`.

Raid mix per size: ~40% Shahed-136-class OWA (half high with a steep terminal dive, half low), ~35% Gerbera-class decoys, ~20% FPV (1/3 fiber-optic), Lancet-class LM from N=60; 3 axes, waves at 0/40/80 s.

## What changed

Before, Blue had the same inventory at every raid size: 2 × 35 mm guns with 252 ready rounds each and 4 Coyote-class interceptors. That is 1 interceptor per 7.5 attackers at N=30 and 1 per 30 at N=120. Now the saturation scenarios carry a `defense_scaling` block (`mode: ratio`) that sizes Blue to the raid. The defaults are:
- 2 interceptors per fixed-wing threat, with decoys counted as threats (the planning baseline of two interceptors per Shahed).
- FS-LIDS 4-round launchers, each holding 5 reloads (24 rounds per launcher), with a 120 s reload.
- 30 gun rounds per air threat (Gepard reporting gives 20–40 rounds per Shahed), on 252-round guns.
- 1 jammer per 40 threats.

Sources and caps are in [`docs/CALIBRATION.md`](../../docs/CALIBRATION.md#defence-sizing-ratios-defense_scaling). Every value can be changed in the YAML or with `--set defense_scaling.<key>=<value>`. Added launchers, guns and jammers are sited deterministically on the base, off structure footprints.

| Raid | Ratio inventory | Fixed inventory |
|---|---|---|
| N=30 | 44 interceptors, 4 guns (1,008 ready rds), 1 jammers | 4 interceptors, 2 guns (504 ready rds), 1 jammers |
| N=60 | 96 interceptors, 8 guns (2,016 ready rds), 2 jammers | 4 interceptors, 2 guns (504 ready rds), 1 jammers |
| N=120 | 192 interceptors, 15 guns (3,780 ready rds), 3 jammers | 4 interceptors, 2 guns (504 ready rds), 1 jammers |

## Ratio defaults vs fixed inventory (mean [95% CI], n = 30 CRN seeds)

| Metric | N=30 ratio | N=30 fixed | N=60 ratio | N=60 fixed | N=120 ratio | N=120 fixed |
|---|---|---|---|---|---|---|
| DAL value destroyed (fraction) | 0.083 [0.074, 0.092] | 0.142 [0.135, 0.149] | 0.175 [0.155, 0.196] | 0.242 [0.233, 0.251] | 0.245 [0.228, 0.261] | 0.345 [0.338, 0.352] |
| Strike leak fraction (reached terminal envelope) | 0.105 [0.089, 0.121] | 0.262 [0.240, 0.283] | 0.241 [0.211, 0.271] | 0.425 [0.417, 0.433] | 0.329 [0.311, 0.347] | 0.459 [0.452, 0.466] |
| Warhead detonations (count) | 9.3 [8.7, 9.9] | 13.1 [12.6, 13.6] | 22.6 [21.6, 23.5] | 30.3 [29.8, 30.7] | 52.1 [50.7, 53.6] | 65.1 [64.5, 65.7] |
| Fraction of Red shot down | 0.662 [0.632, 0.693] | 0.360 [0.340, 0.380] | 0.499 [0.473, 0.524] | 0.194 [0.184, 0.204] | 0.358 [0.335, 0.381] | 0.099 [0.094, 0.104] |
| Fraction of Red alive at end | 0.028 [0.013, 0.043] | 0.202 [0.198, 0.207] | 0.125 [0.112, 0.138] | 0.301 [0.294, 0.308] | 0.208 [0.195, 0.220] | 0.359 [0.356, 0.362] |
| Interceptors launched | 19.4 [18.2, 20.7] | 4.0 [4.0, 4.0] | 42.0 [40.3, 43.7] | 4.0 [4.0, 4.0] | 64.0 [64.0, 64.0] | 4.0 [4.0, 4.0] |
| Interceptors expended / inventory | 0.44 [0.41, 0.47] | 1.00 [1.00, 1.00] | 0.44 [0.42, 0.46] | 1.00 [1.00, 1.00] | 0.33 [0.33, 0.33] | 1.00 [1.00, 1.00] |
| Gun rounds fired | 991 [972, 1,009] | 504 [504, 504] | 2,016 [2,016, 2,016] | 504 [504, 504] | 3,780 [3,780, 3,780] | 504 [504, 504] |
| Gun rounds fired / ready rounds | 0.98 [0.96, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Blue munitions spent (USD) | 3,221,121 [3,083,462, 3,358,781] | 1,050,160 [1,050,160, 1,050,160] | 6,800,640 [6,630,793, 6,970,487] | 1,050,160 [1,050,160, 1,050,160] | 11,276,200 [11,276,200, 11,276,200] | 1,050,160 [1,050,160, 1,050,160] |
| Munitions exchange ratio (Blue $ spent / Red $ shot down) | 7.40 [6.87, 7.93] | 4.09 [3.94, 4.23] | 9.01 [8.52, 9.50] | 2.79 [2.73, 2.85] | 8.45 [8.00, 8.91] | 1.85 [1.75, 1.96] |
| CER ((Blue assets lost + munitions) / Red raid cost) | 5.36 [5.07, 5.64] | 2.98 [2.75, 3.21] | 7.53 [6.90, 8.17] | 5.43 [5.30, 5.57] | 5.92 [5.38, 6.45] | 6.28 [6.15, 6.40] |

### Paired differences, ratio − fixed (same seeds)

| Metric | N=30 | N=60 | N=120 |
|---|---|---|---|
| DAL value destroyed (fraction) | -0.059 [-0.070, -0.049] | -0.067 [-0.086, -0.048] | -0.100 [-0.120, -0.080] |
| Strike leak fraction (reached terminal envelope) | -0.157 [-0.182, -0.132] | -0.184 [-0.213, -0.155] | -0.130 [-0.151, -0.109] |
| Warhead detonations (count) | -3.8 [-4.7, -3.0] | -7.7 [-8.6, -6.8] | -12.9 [-14.7, -11.2] |
| Fraction of Red shot down | +0.302 [+0.265, +0.339] | +0.304 [+0.280, +0.329] | +0.259 [+0.234, +0.284] |
| Munitions exchange ratio (Blue $ spent / Red $ shot down) | +3.32 [+2.76, +3.87] | +6.22 [+5.74, +6.70] | +6.60 [+6.11, +7.08] |
| CER ((Blue assets lost + munitions) / Red raid cost) | +2.38 [+2.03, +2.72] | +2.10 [+1.48, +2.72] | -0.36 [-0.95, +0.22] |

### By attacker class (pooled over seeds: shot down / launched; ratio vs fixed)

| Class | N=30 | N=60 | N=120 |
|---|---|---|---|
| `decoy_gerbera` | 0.92 vs 0.39 | 0.64 vs 0.14 | 0.44 vs 0.01 |
| `fpv_fiber` | 0.50 vs 0.30 | 0.41 vs 0.05 | 0.09 vs 0.00 |
| `fpv_rf` | 0.46 vs 0.32 | 0.26 vs 0.19 | 0.00 vs 0.00 |
| `lm_lancet3` | — vs — | 0.14 vs 0.00 | 0.07 vs 0.00 |
| `owa_shahed136` | 0.58 vs 0.36 | 0.51 vs 0.29 | 0.48 vs 0.24 |

## Interceptors-per-threat sweep at N=60 (gun / jammer ratios at defaults; n = 30 CRN seeds)

| interceptors_per_threat | Inventory | DAL destroyed | Strike leak | Red shot down | Interceptors launched | Interceptors expended / inventory | Munitions exchange | Δ DAL vs 2.0 (paired) |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 24 interceptors | 0.200 [0.189, 0.210] | 0.290 [0.273, 0.306] | 0.416 [0.398, 0.433] | 8.0 [8.0, 8.0] | 0.33 [0.33, 0.33] | 5.06 [4.85, 5.27] | +0.024 [+0.003, +0.046] |
| 1 | 48 interceptors | 0.183 [0.168, 0.197] | 0.239 [0.223, 0.256] | 0.452 [0.432, 0.471] | 19.7 [19.1, 20.4] | 0.41 [0.40, 0.43] | 6.21 [6.02, 6.41] | +0.007 [-0.016, +0.030] |
| 2 | 96 interceptors | 0.175 [0.155, 0.196] | 0.241 [0.211, 0.271] | 0.499 [0.473, 0.524] | 42.0 [40.3, 43.7] | 0.44 [0.42, 0.46] | 9.01 [8.52, 9.50] | — |
| fixed (4 rails) | 4 interceptors, 2 guns | 0.242 [0.233, 0.251] | 0.425 [0.417, 0.433] | 0.194 [0.184, 0.204] | 4.0 [4.0, 4.0] | 1.00 [1.00, 1.00] | 2.79 [2.73, 2.85] | — |

Rows with ratio < 2 still carry the default gun and jammer scaling (8 guns and 2 jammers at N=60), so the sweep isolates the interceptor ratio.

![Fixed vs raid-sized inventory](ratio_vs_fixed.png)

![Interceptor ratio sweep](ratio_sweep_n60.png)

![Magazine use and cost exchange](ratio_magazine_cost.png)

## Findings (comparative, this laydown only)

1. **Sizing Blue to the raid helps at every size, but does not remove saturation.** Against the fixed laydown, paired DAL value destroyed falls by 0.059 / 0.067 / 0.100 at N=30 / 60 / 120 (CIs in the paired table, none include zero) and the share of the raid shot down rises by about 0.26-0.30. At N=120 Red still destroys 0.245 of the DAL and 0.208 of Red is alive at the end.
2. **Magazine depth is still the limit.** The guns fire 100% of their ready rounds at N=60 and N=120 (and 0.98 at N=30), even with 2,016 and 3,780 rounds. Interceptors launched are capped by launcher reload, not inventory: at N=120 every seed launches exactly 64 of 192 (8 launchers, 4 rails, one 120 s reload completed each). The reload time is an assumption, so this cap is a modelling limit worth testing before leaning on it.
3. **More interceptors per threat has diminishing returns.** At N=60, going from 0.5 to 2 interceptors per threat moves DAL destroyed from 0.200 to 0.175 (paired +0.024 [+0.003, +0.046] for 0.5 vs 2); 1 vs 2 is not distinguishable (+0.007 [-0.016, +0.030]). Interceptors launched do not scale with inventory (8 / 19.7 / 42.0).
4. **The cost exchange gets worse as Blue buys more.** Munitions spent rise from $1.05M to $3.2M / $6.8M / $11.3M, so Blue $ spent per Red $ shot down goes up (7.40 / 9.01 / 8.45 vs 4.09 / 2.79 / 1.85 fixed). CER, which counts assets lost, is worse with ratio at N=30 and N=60 and indistinguishable at N=120 (paired -0.36 [-0.95, +0.22]). Launcher and gun purchase cost is not in CER, so the real exchange is worse still.
5. **Decoys are the main beneficiary.** Gerbera-class decoys shot down: 0.92 / 0.64 / 0.44 (ratio) vs 0.39 / 0.14 / 0.01 (fixed); Shahed-class: 0.58 / 0.51 / 0.48 vs 0.36 / 0.29 / 0.24. A bigger magazine still spends a large share on decoys that count as threats (`count_decoys: true`).

## Previous fixed-inventory results (as first published)

These were produced before `defense_scaling` existed (git `160ed2a`), with the fixed fob_m5 laydown at every raid size. The archived report is [REPORT_fixed_inventory.md](REPORT_fixed_inventory.md). The `fixed` arm above re-runs that laydown on the current code with the same seeds.

### Results (mean [95% CI], n = 30 CRN seeds per size)

| Metric | N=30 | N=60 | N=120 |
|---|---|---|---|
| DAL value destroyed (fraction) | 0.142 [0.135, 0.149] | 0.242 [0.233, 0.251] | 0.345 [0.338, 0.352] |
| Strike leak fraction (reached terminal envelope) | 0.262 [0.240, 0.283] | 0.425 [0.417, 0.433] | 0.459 [0.452, 0.466] |
| Warhead detonations (count) | 13.1 [12.6, 13.6] | 30.3 [29.8, 30.7] | 65.1 [64.5, 65.7] |
| Fraction of Red shot down | 0.360 [0.340, 0.380] | 0.194 [0.184, 0.204] | 0.099 [0.094, 0.104] |
| Fraction of Red alive at end | 0.202 [0.198, 0.207] | 0.301 [0.294, 0.308] | 0.359 [0.356, 0.362] |
| Gun rounds fired / ready magazine | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Interceptors expended / rails | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Blue munitions spent (USD) | 1,050,160 [1,050,160, 1,050,160] | 1,050,160 [1,050,160, 1,050,160] | 1,050,160 [1,050,160, 1,050,160] |
| Red raid cost (USD) | 706,000 [706,000, 706,000] | 1,525,000 [1,525,000, 1,525,000] | 3,050,000 [3,050,000, 3,050,000] |
| Munitions exchange ratio (Blue $ spent / Red $ shot down) | 4.09 [3.94, 4.23] | 2.79 [2.73, 2.85] | 1.85 [1.75, 1.96] |
| CER ((Blue assets lost + munitions) / Red raid cost) | 2.98 [2.75, 3.21] | 5.43 [5.30, 5.57] | 6.28 [6.15, 6.40] |

#### Paired differences (CRN, same seeds)

| Metric | N=60 − N=30 | N=120 − N=60 |
|---|---|---|
| DAL value destroyed (fraction) | 0.100 [0.090, 0.110] | 0.103 [0.093, 0.113] |
| Strike leak fraction (reached terminal envelope) | 0.163 [0.141, 0.185] | 0.034 [0.023, 0.046] |
| Warhead detonations (count) | 17.1 [16.5, 17.8] | 34.8 [34.1, 35.5] |
| Fraction of Red shot down | -0.166 [-0.185, -0.146] | -0.096 [-0.106, -0.085] |
| Fraction of Red alive at end | 0.099 [0.091, 0.107] | 0.058 [0.052, 0.064] |
| Gun rounds fired / ready magazine | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

#### By attacker class (pooled over seeds: shot down / launched, alive at end, link-jam drops)

| Class | N=30 | N=60 | N=120 |
|---|---|---|---|
| `decoy_gerbera` | 0.39 shot, 0.61 alive, 0.00 jam-drop | 0.14 shot, 0.86 alive, 0.00 jam-drop | 0.01 shot, 0.99 alive, 0.00 jam-drop |
| `fpv_fiber` | 0.30 shot, 0.00 alive, 0.00 jam-drop | 0.05 shot, 0.01 alive, 0.00 jam-drop | 0.00 shot, 0.03 alive, 0.00 jam-drop |
| `fpv_rf` | 0.32 shot, 0.00 alive, 0.68 jam-drop | 0.19 shot, 0.00 alive, 0.62 jam-drop | 0.00 shot, 0.01 alive, 0.93 jam-drop |
| `lm_lancet3` | — | 0.00 shot, 0.01 alive, 0.00 jam-drop | 0.00 shot, 0.17 alive, 0.00 jam-drop |
| `owa_shahed136` | 0.36 shot, 0.00 alive, 0.00 jam-drop | 0.29 shot, 0.00 alive, 0.00 jam-drop | 0.24 shot, 0.00 alive, 0.00 jam-drop |

#### Findings (comparative, this laydown only)

1. **Saturation is magazine-limited.** Both 35 mm guns fire their full 252-round ready magazines and all 4 interceptor rails are expended at every raid size (CI width 0), so Blue spend is fixed at $1,050,160 while the share of the raid shot down falls 0.36 -> 0.10.  The 300 s crew reload (assumption) rarely completes inside the 300 s raid window.
2. **DAL destroyed grows sub-linearly with raid size** (0.142 -> 0.345 for 4x the platforms): extra strikers fall on already-destroyed or redundant aimpoints, and coordinate-guided OWA cannot re-target.
3. **Decoys soak up fires:** at N=30 Gerbera-class decoys are shot down at about the same rate as the OWA they imitate (per-class table), i.e. they absorb rounds and interceptors that would otherwise go to warhead-carrying airframes; at N=120 almost all survive because the magazines are already dry.
4. **EW matters for RF FPVs only:** most RF-link FPVs fall to link-loss failsafe (jam-drop column); fiber FPVs and CRPA-equipped OWA are unaffected, consistent with open reporting.
5. **Cost exchange:** Blue munitions $ per Red $ shot down improves with raid size only because the fixed magazine is spent on a richer target set; whole-engagement CER (incl. Blue assets lost) worsens.


![Raid size vs outcome](raid_size_outcome.png)

![Magazine depletion and cost exchange](magazine_cost.png)

Reproduction check: the `fixed` arm on the current code matches the published per-seed DAL value on 90/90 (size, seed) pairs.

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

Additional caveats:
1. Airframe and effector parameters are open-source *class* values, and several are assumptions (docs/CALIBRATION.md).
2. The sizing ratios are planning heuristics. Launcher reload time, jammer density, caps and siting are assumptions.
3. Red's raid is scripted and does not adapt to the larger defence.
4. Blue fire control assigns one interceptor per track (shoot-look-shoot). There is no operator saturation, and the gun fire-control radars are independent per gun.
5. Results come from one fictional FOB laydown, so they compare arms on this laydown only.
6. Inventory cost (launchers and guns bought) is not in CER; only munitions spent and assets lost are.
