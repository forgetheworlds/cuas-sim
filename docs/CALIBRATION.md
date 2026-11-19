# CALIBRATION.md — open-source calibration of cuas-sim platforms and systems (M5-scale)

**Scope and sensitivity.** Every value below is a *generic, publicly reported performance class* taken from
manufacturer brochures, open government/think-tank reporting (CSIS, ODIN/TRADOC, RUSI, ISW-style), reputable news
(Reuters) and Wikipedia pages with cited sources. Profiles describe classes ("Shahed-136-class OWA"), not specific
units. The defended installation ("FOB Valley") is fictional; no real site is modelled or targeted. Where sources
give a range we pick a mid/conservative value; where no open source exists the value is marked **assumption**.
Results remain comparative evidence under the Model Validity Envelope (SPEC §8.4), not proof.

**How it is applied.** `platforms/profiles.py` holds the values. Red platforms opt in with `airframe: <profile>`;
a scenario opts Blue/EW in with `calibration: osint_2026`. Without them every M0–M5 model is unchanged and
bit-identical (verified: `runs/m5_scale/regress_before*.json` hashes == after). The sealed gauntlet suites and
`MANIFEST.sha256` are untouched.

## Red platforms

| Parameter | Legacy sim value | Open-source value / range | Source | Chosen |
|---|---|---|---|---|
| **Shahed-136 / Geran-2 class OWA** (`owa_shahed136`) | generic AIR_FIXED_WING | | | |
| Cruise speed | 36–42 m/s (130–150 km/h) | ~180 km/h typical; 160–220 km/h | [CSIS][csis-shahed], [GlobalSecurity][gs-shahed] | 50.0 m/s (180 km/h) |
| Max level speed | v_max 55 m/s (198 km/h) | ~185 km/h | [Wikipedia][wp-shahed] | 51.4 m/s |
| Terminal dive speed | clamped at 55 m/s | ~90 m/s (~320 km/h), up to ~400 km/h reported (2025 dive tactic) | [Defence Blog][dive1], [Euromaidan Press][dive2] | ~90 m/s emergent (v_dive 90, power-off dive drag) |
| Cruise / attack altitude | 1150–1250 m ASL / 90 m AGL | ~1 km typical; 2025: 2–2.5 km cruise (up to 4–5 km) then steep dive | [GlobalSecurity][gs-shahed], [dive2] | high: 2400 m ASL (~1.8 km AGL), low: 120 m AGL |
| Dive angle limit | 60° | steep dive (2025 reporting) | [dive1] | 70° |
| Mass / span | n/a / 1.8 m (r 0.9) | ~200 kg (≤240 kg), 2.5 m span, 3.5 m long | [Wikipedia][wp-shahed] | 200 kg / 2.5 m |
| Warhead | 8 kg | 30–50 kg (Iran), 50–90 kg (Russian builds) | [Wikipedia][wp-shahed], [Kyiv Post][kp-shahed] | 50 kg |
| Engine / thrust | Tmax 120 N on 25 kg | MD-550 ~50 hp two-stroke pusher | [CSIS][csis-shahed] | a_T 2.2 m/s² (37 kW×η0.6 at 51 m/s) |
| Endurance / range | 1800 s energy | up to ~11.5 h; 1,000–2,500 km | [GlobalSecurity][gs-shahed] | 11.5 h (never binding on an 8 km map) |
| RCS | 0.05 m² | full-airframe model: median 0.23–0.28 m², mean 1.6–2.1 m²; frontal estimates ~0.01 m² | [RCS study][rcs-shahed] | 0.2 m² (aspect-modulated) |
| Guidance | EO/IR terminal seeker (all strikes) | GNSS + INS, CRPA "Kometa" anti-jam; fixed-coordinate baseline | [Motioncreed][mc-shahed], [GlobalSecurity][gs-shahed] | **coordinate-guided**, CRPA (J/S tol 50 dB), aim σ 6 m (**assumption**) |
| Unit cost | 18,000 | $20–50k (Iran), $30–80k (Geran-2), $193k export | [Wikipedia][wp-shahed] | 50,000 |
| Bank limit / roll rate | n_max 4 g, 1.2 rad/s | not published | — | 35° bank, 0.6 rad/s (**assumption**) |
| **Gerbera class decoy** (`decoy_gerbera`) | `decoy`, 30 m/s, 0.08 m² | | | |
| Max speed | 30 m/s | 160 km/h | [Reuters][reuters-gerbera] | v_max 44.4 m/s, cruise 38.9 m/s (140 km/h) |
| Mass / span | — | ≤18 kg, 2.5 m span | [Reuters][reuters-gerbera] | 18 kg / 2.5 m |
| Radar signature | 0.08 m² | Luneburg-lens reflector imitating Shahed returns, 0.05–2.9 m² | [Defense Express][lune], [Ivanets 2025][lune2] | 0.3 m² (≥ Shahed, draws fire) |
| Warhead / cost | 0 / 3,000 | usually none (some 10 kg); ~$10k | [ODIN][odin-gerbera], [ISIS][isis-gerbera] | 0 kg / 10,000 |
| Nav / EW | — | Kometa-M12 CRPA + INS | [ODIN][odin-gerbera] | CRPA (50 dB) |
| **Lancet-3 class loitering munition** (`lm_lancet3`) | (none) | | | |
| Cruise / dive | — | 80–110 km/h cruise, ~300 km/h terminal dive | [GlobalSecurity][gs-lancet], [ArmyRecognition][ar-lancet] | 26.4 m/s cruise, 30.6 max, 83.3 dive |
| Mass / warhead / endurance | — | 12 kg / 3 kg / 40 min | [GlobalSecurity][gs-lancet] | 12 kg / 3 kg / 40 min |
| Cost | — | not officially published (~$35k widely quoted) | — | 35,000 (**assumption**) |
| **FPV strike quad (RF link)** (`fpv_rf`) | AIR_QUADCOPTER 26 m/s, 2 kg wh, $6k | | | |
| Speed | v_max 32 m/s (115 km/h), cruise 26 | 120–150 km/h typical; racing up to 250 km/h | [Lviv Herald][lviv], [AARC][aarc] | cruise 30.6 m/s (110 km/h), max 41.7 m/s (150 km/h) |
| Flight time / range | ~15 min hover energy | 5–10 min; 5–15 km | [Lviv Herald][lviv], [CSIS][csis-fpv] | 8 min at cruise |
| Warhead | 2 kg | 0.8–1.5 kg shaped charge; RPG-7-derived ~2–2.6 kg | [RUSI][rusi], [Lviv Herald][lviv] | 1.5 kg |
| Cost | 6,000 | $200–1,000 | [CSIS][csis-fpv] | 500 |
| RCS | 0.03 + μD 0.025 | small quads ~0.02–0.06 m² X-band (Phantom); μD measurable | [Sensors 2019][rcs-quad] | 0.012 m² + μD floor 0.02 m² |
| EW behaviour | GNSS drift only | RF link loss → Betaflight failsafe: stage-1 guard 1.5 s (throttle cut), then disarm & drop | [Betaflight][bf] | link J/S tol 6 dB (**assumption**), 1.5 s guard, ballistic fall |
| **Fiber-optic FPV** (`fpv_fiber`) | — | RF jamming cannot cut the link | [US Army][fiber], [TWZ][twz-fiber] | link immune; 25 m/s cruise, 33 m/s max (spool drag, **assumption**) |

## Blue sensors and effectors (`calibration: osint_2026`)

| Parameter | Legacy sim value | Open-source value / range | Source | Chosen |
|---|---|---|---|---|
| Surveillance radar single-look R50 | **~0.8 km for 0.05 m²** (K=1.5e14; the code comment claimed 4 km) | C-UAS AESA: "nano UAV" max detection 10 km (ieMHR); EchoGuard 0.01 m² at ~1 km | [DRS RADA][iemhr], [Echodyne][echoguard] | K s.t. Pd=0.5 at 5 km for 0.01 m² (conservative vs vendor max), 1 Hz revisit, 15 km instrumented |
| Gun: calibre / mount | generic "SHORAD turret" | Oerlikon Revolver Gun Mk3 (Skynex), 35×228 mm | [Rheinmetall Mk3][mk3] | 35 mm revolver class |
| Muzzle velocity | 1000 m/s, no decay | AHEAD 1,050 m/s | [Rheinmetall AHEAD][ahead] | 1,050 m/s, v = v0·e^(−s/7950 m) (~720 m/s at 3 km; **assumption** fitted to 8.2 s ≈ 5 km self-destruct) |
| Effective range | 2,500 m | up to 4,000 m | [Mk3][mk3] | 4,000 m max; open fire ≤ 2,000 m vs small UAS (**assumption**, doctrine) |
| Rate of fire / burst | 1 "burst" (= 1 airburst) per 1.2 s | 1,000 rds/min; Skynex bursts ~10 rounds; Gepard 7–11 (up to 20–40) rounds per Shahed | [Mk3][mk3], [Defense Express AHEAD][dx-ahead], [Defense Express Gepard][dx-gepard] | 10-round bursts at 1,000 rpm, each round its own airburst |
| Magazine | 40 bursts | 252 ready rounds | [Mk3][mk3] | 252 rounds, 300 s crew reload (**assumption**) |
| Slew | 90°/s az+el | traverse 115°/s, elevation 57°/s | [Mk3][mk3] | 115°/s / 57°/s |
| Dispersion | 0.4° (7 mrad) | ammo dispersion ≤ 1.0 mil | [AHEAD][ahead] | 1.0 mrad per round + 0.5 mrad burst-common FC/servo error (**assumption**) |
| Sub-projectiles | 150 in a 15 m cone | 152 × 3.3 g tungsten, ejected just ahead of the target | [AHEAD][ahead] | 152 in a 3.5 m-radius cone at the target (**assumption** on ejection geometry); per-target vulnerable area (Shahed 0.5, Gerbera 0.25, FPV 0.04 m², **assumption**) |
| Gun fire control | fires on C2 cue (FC refine if within 3 km) | own Ku/X-band tracking radar + EO, autonomous tracking | [Skynex brochure][skynex] | fires only with organic FC lock, FC range 4 km |
| Round cost | $500 / burst | ~€1,120 (~$1,290) per AHEAD round | [Defense Express AHEAD][dx-ahead] | $1,290 per round |
| Interceptor class | boost 80 m/s² 1.5 s, sustain 8 s, 25 g, $25k (~200 m/s peak) | Coyote Block 2: 555–595 km/h, 10–15 km, ~$100–125k | [World of Interceptors][coyote], [US Army][army-coyote] | 160 m/s (40 + 60×2), turbine sustain 75 s (~12 km), 10 g (**assumption**), $100k |
| EO/IR detection | 1.5 km for every target | thermal C-UAS EO: detect Group-1 0.5–1.5 km | [Circle Optics][eo1], [FLIR][flir] | Johnson scaling: 1 km per 0.35 m critical dimension, cap 6 km |
| C2 latency | LogNormal median 1.5 s | not published per system | — | unchanged (**assumption**) |
| Jammer | J/S proxy 5e6/R² ≥ 1 (cut-off 2.2 km) | link-budget J/S physics | [MIT LL][mitll], [GPS World][gpsw] | 50 dBm EIRP per band (**assumption**), ±30° beam |
| GNSS jam tolerance | n/a | commercial single-antenna loses lock ~23–29 dB J/S; CRPA adds ~20–40 dB (43–50 dB) | [Stanford/ION][ion], [GPS World][gpsw] | 28 dB consumer, 50 dB CRPA; GNSS signal −130 dBm |
| INS drift when jammed | position random walk 2 m/√s | tactical MEMS ~1 % of distance per 10 min (<400 m after 10 min aided) | [SBG][sbg] | accel bias 0.005 m/s² (OWA, tactical-ish), 0.01–0.05 (consumer) + VRW; error grows ~½bt² |

## Defence sizing ratios (`defense_scaling`)

The fob_m5 laydown has a fixed Blue inventory (2 × 35 mm guns with 252 ready rounds each, one launcher with 4
interceptors). Against 30–120 attackers that gives 1 interceptor per 7.5–30 attackers and 4–17 gun rounds per
attacker, so every magazine ran dry at every raid size. With `defense_scaling: {mode: ratio}` the scenario sizes
Blue to its own raid (what a planner sizes against: the *expected* raid, not live truth). The saturation scenarios use
`ratio` with these defaults. All other scenarios, and the sealed gauntlet, have no block or `mode: fixed`, which
leaves them bit-identical (`runs/m5_scale/ratio_regress.json`: telemetry hashes before == after the change).

| Key | Default | Basis | Source |
|---|---|---|---|
| `mode` | `fixed` (`ratio` in `saturation_*`) | `fixed` = the order as written | — |
| `interceptors_per_threat` | 2.0 | Planning baseline of two interceptors per Shahed-class drone. Ukrainian reporting gives 2–3 launched per Shahed at a ~68% single-shot hit rate. The sim's fire control assigns one interceptor per track and re-engages on a miss, so the second round is used shoot-look-shoot rather than as a simultaneous salvo. | [RBC-Ukraine][rbc-2per], [Sen 2026][sen-2026] |
| `count_decoys`, `decoy_weight` | true, 1.0 | Radar-reflector decoys (Gerbera class) are hard to tell from armed OWA on radar, so they are sized as threats. Set `decoy_weight` < 1 to model partial discrimination. | [Reuters][reuters-gerbera], [Sen 2026][sen-2026] |
| `fpv_weight_interceptors` | 0.0 | FPVs are left to guns and EW, not Coyote-class interceptors (cost and short exposure). **Assumption.** | — |
| `fpv_weight_guns` | 1.0 | Guns size against every air threat. | — |
| `rails_per_launcher` | 4 | FS-LIDS fixed-site Coyote "4-pack" launcher | [SRC LIDS brochure][lids], [TWZ][twz-coyote] |
| `reloads_per_launcher` | 5 (24 rounds per launcher) | UAE FMS case: 10 FS-LIDS systems with 240 Coyote Block 2 = 24 rounds per system = 4 ready + 5 reloads | [Federal Register 2026-07242][fr-uae] |
| `launcher_reload_s` | 120 s | The vendor claims "rapid reload capability" but publishes no time. **Assumption.** | [SRC LIDS brochure][lids] |
| `gun_rounds_per_threat` | 30 | Gepard crews report 20–40 rounds of 35 mm per Shahed. The calibrated sim gives ~35–40 rounds per gun kill (above). | [Defense Express Gepard][dx-gepard] |
| `gun_ready_rounds`, `gun_reload_s` | 252, 300 s | Revolver Gun Mk3 has 252 ready rounds. The reload time is an **assumption** (unchanged). | [Mk3][mk3] |
| `threats_per_jammer` | 40 (1–4 jammers) | One RF jammer site per 40 expected threats. **Assumption**, because jammers are area effects. 0 keeps the scenario's jammers. | — |
| `min_*` / `max_*` caps | interceptors 0–480, launchers 0–20, guns 0–16, jammers 1–4 | Logistics / footprint limits for one FOB. **Assumption.** | — |
| `site_center_xy`, `site_radius_xy`, `site_clearance_m`, `site_spacing_m` | FOB centre (5720, 2450), ellipse 700 × 340 m, 15 m, 40 m | Added emplacements go on a deterministic golden-angle lattice inside the perimeter. They are nudged off structure footprints (the same clearance test as the masking-aware siting, `terrain/siting.py::_clear`) and kept ≥ 40 m from other Blue sites. | — |

Counting rule: each Red air platform counts as 1 threat, decoys count `decoy_weight` (0 if `count_decoys: false`),
and FPV quads count `fpv_weight_*`. Then:
- interceptors = ⌈T_ix × `interceptors_per_threat`⌉
- launchers = ⌈interceptors / (rails × (1 + reloads))⌉
- guns = ⌈T_gun × `gun_rounds_per_threat` / `gun_ready_rounds`⌉
- jammers = ⌈T_all / `threats_per_jammer`⌉

Each count is clamped to its caps. Existing emplacements are armed first. Any the ratio does not need stay on the map
unarmed, so the defended-asset list and DAL weights are unchanged.

Inventory under the defaults:

| Raid | Interceptor threats | Interceptors (launchers) | Guns (ready rounds) | Jammers |
|---|---|---|---|---|
| 30 | 22 | 44 (2) | 4 (1,008) | 1 |
| 60 | 48 | 96 (4) | 8 (2,016) | 2 |
| 120 | 96 | 192 (8) | 15 (3,780) | 3 |

[rbc-2per]: https://newsukraine.rbc.ua/news/zelenskyy-outlines-formula-to-counter-shahed-1768917526.html
[sen-2026]: https://www.linkedin.com/pulse/ukrainian-drone-interception-2025-2026-robi-sen-jnevc
[lids]: https://www.srcinc.com/pdf/lids-family-of-systems-brochure.pdf
[twz-coyote]: https://www.twz.com/drastic-increase-in-army-coyote-drone-interceptor-purchase-plans
[fr-uae]: https://www.govinfo.gov/content/pkg/FR-2026-04-15/html/2026-07242.htm

## Behaviours fixed in the calibrated kernel
1. **OWA terminal dive accelerates** (energy model with power-off dive drag) instead of being clamped at cruise v_max.
2. **Shahed/Gerbera are coordinate-guided** (no seeker): they dive at the intel aimpoint *as their navigation
   estimate sees it*, so GNSS denial → INS drift → impact offset. Coordinate locks are kept even if the aimpoint
   is already destroyed (they cannot know). FPVs (operator video) and Lancets (EO/TV) keep the EO terminal model.
3. **Jamming degrades instead of killing:** GNSS loss is a J/S threshold per receiver class; INS error grows
   with time. FPV RF links fail by J/S vs the GCS uplink (burn-through near the GCS), with Betaflight failsafe
   (1.5 s throttle-cut guard, then disarm and fall). Fiber FPVs and autonomous OWA are immune to link jamming.
4. **Gun fires bursts of real rounds** from a 252-round magazine with per-round dispersion, decelerating shells
   (longer time of flight → larger maneuver miss), separate az/el slew rates, organic FC lock and reload time.
   Emergent check (saturation_30, 2 seeds): ~35–40 rounds per gun kill vs open-source 7–11 typical / 20–40 rounds
   per Shahed for 35 mm guns — upper end of the reported range (our raid includes orbiting decoys and FPVs).
5. **Interceptors** sized as Coyote-Block-2-class (slower, costlier, lower g than the legacy missile-like model).
6. **Staggered launches** (`launch_t`), multi-axis waves, and configurable WorldState capacity for 100+ attackers.

[csis-shahed]: https://missilethreat.csis.org/missile/shahed-131-and-136/
[gs-shahed]: https://www.globalsecurity.org/military/world/iran/shahed-136.htm
[wp-shahed]: https://en.wikipedia.org/wiki/HESA_Shahed_136
[kp-shahed]: https://www.kyivpost.com/post/25204
[mc-shahed]: https://motioncreed.com/systems/shahed/
[rcs-shahed]: https://doi.org/10.30748/nitps.2023.51.07
[dive1]: https://defence-blog.com/russian-kamikaze-drones-evade-air-defenses-with-steep-dive-strikes/
[dive2]: https://euromaidanpress.com/2025/06/11/russia-drone-tactic-change/
[reuters-gerbera]: https://www.reuters.com/business/aerospace-defense/what-are-gerbera-drones-used-poland-incursion-2025-09-10/
[odin-gerbera]: https://odin.t2com.army.mil/WEG/Asset/Gerbera_Russian_Unmanned_Aerial_Vehicle_(UAV)
[isis-gerbera]: https://isis-online.org/isis-reports/russian-decoy-drones-that-depend-on-western-parts-pose-a-great-challenge/
[lune]: https://en.defence-ua.com/weapon_and_tech/how_and_why_russia_uses_luneburg_lenses_in_drones_and_whether_the_armed_forces_of_ukraine_have_them-12265.html
[lune2]: https://doi.org/10.37701/ts.09.2025.07
[gs-lancet]: https://www.globalsecurity.org/military/world/russia/lancet-specs.htm
[ar-lancet]: https://www.armyrecognition.com/military-products/army/unmanned-systems/unmanned-aerial-vehicles/lancet-3-loitering-munition-kamikaze-drone-russia-data-fact-sheet
[lviv]: https://www.lvivherald.com/post/eyes-in-the-sky-a-comprehensive-survey-of-ukrainian-unmanned-aerial-vehicles-uavs
[aarc]: https://researchcentre.army.gov.au/library/land-power-forum/rapid-advance-uncrewed-aerial-system-technology-and-operating-concepts-russia-ukraine-conflict
[csis-fpv]: https://www.csis.org/analysis/russia-ukraine-drone-war-innovation-frontlines-and-beyond
[rusi]: https://static.rusi.org/mass-precision-strike-final.pdf
[rcs-quad]: https://doi.org/10.3390/s19071517
[bf]: https://betaflight.com/docs/wiki/guides/current/Failsafe
[fiber]: https://www.army.mil/article/287737/fiber_optic_drones_posing_a_significant_c_uas_challenge
[twz-fiber]: https://www.twz.com/news-features/inside-ukraines-fiber-optic-drone-war
[iemhr]: https://www.drsrada.com/products/iemhr
[echoguard]: https://www.echodyne.com/radar-systems/echoguard
[mk3]: https://www.rheinmetall.com/Rheinmetall%20Group/brochure-download/Air-Defence/D712e0923-Oerlikon-Revolver-Gun-Mk3.pdf
[ahead]: https://www.rheinmetall.com/Rheinmetall%20Group/brochure-download/Weapon-Ammmunition/D108e0721-Ahead-KETF-35x228-PMD062-RWMS.pdf
[skynex]: https://www.rheinmetall.com/Rheinmetall%20Group/brochure-download/Air-Defence/B200e0424-Oerlikon-Skynex-air-defence-system.pdf
[dx-ahead]: https://en.defence-ua.com/industries/engineering_behind_rheinmetalls_ahead_round_explains_both_its_lethality_its_price_tag-18689.html
[dx-gepard]: https://en.defence-ua.com/news/how_gepard_spaag_takes_down_shahed_drones_and_why_its_so_effective_in_doing_so_ukrainian_operators_explain-8093.html
[coyote]: https://worldofinterceptors.com/systems/coyote-block-2
[army-coyote]: https://www.army.mil/article/273625/army_announces_rapid_acquisition_authority_contract_for_coyote_interceptors
[eo1]: https://circleoptics.com/wp-content/uploads/2026/03/Circle_Pegasus-C-UAS-Camera-System.pdf
[flir]: https://oem.flir.com/learn/discover/thermal-infrared-sensor-design-considerations-for-counter-uas-defense/
[mitll]: https://archive.ll.mit.edu/publications/journal/pdf/vol14_no2/14_2interferencemitigation.pdf
[gpsw]: https://gge.ext.unb.ca/Resources/gpsworld.february04.pdf
[ion]: https://web.stanford.edu/group/scpnt/gpslab/pubs/papers/Chen_IONITM_2013.pdf
[sbg]: https://www.sbg-systems.com/wp-content/uploads/SBG-Test-Report-Performance-evaluation-in-GNSS-denied-airborne-applications.pdf
