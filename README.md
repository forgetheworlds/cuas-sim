# cuas-sim

A drone-swarm-versus-air-defense simulator, built to find out which attacks and defenses actually hold up.

Red flies Shahed-class strike drones, decoys, Lancet-class loitering munitions and FPV quads at a fictional forward operating base in mountain terrain. Blue defends it with a radar, cameras, jammers, a 35 mm airburst gun and Coyote-class interceptors. Everything runs at 50 Hz in a headless Python kernel, and a Three.js viewer replays the telemetry. An automated red team keeps trying to beat the defense, and an adaptive commander keeps trying to beat the red team.

**All numbers below are simulated. They are comparative evidence under stated assumptions, not proof of how a real engagement would go.** Every report prints the Model Validity Envelope (summarized at the bottom) so the limits travel with the results.

<p align="center">
  <a href="runs/m5_scale/sat120_raid_split.mp4"><img src="docs/assets/raid-120.gif" width="860" alt="A 120-drone raid on the forward operating base: tactical C2 map on the left, cinematic view of the base on the right"></a><br>
  <em>A 120-drone raid, C2 map on the left and the base on the right. 3x time-lapse, simulated, one median-damage episode. Click for the full 30 s MP4.</em>
</p>

<p align="center">
  <img src="docs/assets/fob-base-raid.gif" width="860" alt="Cinematic view of strike drones hitting the forward operating base, with an explosion and smoke over the airfield"><br>
  <em>A raid on the forward operating base: a strike lands near the airfield and leaves a smoke plume (single illustrative episode).</em>
</p>

<p align="center">
  <img src="docs/assets/champion-split-raid.gif" width="860" alt="Split view: tactical C2 map with sites and threat symbols on the left, chase camera following a diving strike drone on the right"><br>
  <em>The red-team champion's split raid, C2 map on the left and chase camera on the right. One episode, not the mean: in this one it actually scored lower than the first-generation plan.</em>
</p>

## Why this exists

Most of what gets said about drone swarms and counter-drone defense is anecdote. One video of a gun shredding a quad, one story of a radar getting swamped. I wanted something where you can change one thing, rerun the same raid on the same random draws, and get a confidence interval on whether it mattered.

The other reason is that attack plans that look clever usually work because of something they got lucky with in the setup. So the simulator is built to be adversarial against itself: a red team evolves plans against sealed scenarios it never gets to see, and then I check whether those plans survive a defense that adapts back, or a more realistic base.

## How I approach it

**Truth isolation.**
Agents never see ground truth. Red and Blue only get what their own sensors report, and import-linter contracts fail the build if any policy code imports the truth state. If a tactic works, it has to work through a noisy radar track, not because the code knew where everything was.

**Paired statistics instead of single runs.**
Every subsystem gets its own seeded random stream, so two variants can be run on exactly the same draws (common random numbers). Differences are reported as paired 95% confidence intervals. A "win" whose interval includes zero is called out as not significant.

**A red-teaming gauntlet with sealed test sets.**
A strategy agent reads after-action reports from a dev suite, mutates the attack plan (reroute, retarget, add a drone), tunes it with Optuna, and gets scored on a sealed held-out suite it never sees. A plan only gets promoted if it beats the current champion on the identical held-out grid. A read-only proof checks the agent never touched the sealed files.

**Physics calibrated from open sources.**
Speeds, altitudes, warheads, radar cross-sections, gun bursts, interceptor speeds and jammer power all come from published reporting, with the source and the chosen value for each in [docs/CALIBRATION.md](docs/CALIBRATION.md). For example, a Shahed-class drone cruises at about 180 km/h with a 50 kg warhead and flies to fixed coordinates on GNSS plus INS with no seeker. Anything not published (bank limits, interceptor g-limit, gun reload time) is marked as an assumption.

**A real base, not a list of points.**
The forward operating base has 56 structures: a runway, aircraft shelters, a fuel farm, bermed ammo igloos, a walled command post, a comms tower and SATCOM, generators, barracks and a motor pool. Buildings block line of sight, blast damage depends on how hard each structure is, fires spread, and losing power, command or comms takes down whatever depends on them.

**What I kept honest.**
The earlier scenarios and the sealed gauntlet are bit-identical after every new layer, and regression hashes check it. Raid behavior is scripted waves, not adaptive. The base is fictional and one laydown only.

## Defense sizing

Early on, Blue had the same inventory at every raid size: 2 x 35 mm guns with 252 ready rounds each and 4 interceptors, which is 1 interceptor per 7.5 attackers at 30 drones and 1 per 30 at 120. That mostly tested how fast you run out of ammo. So the scenario now has a `defense_scaling` block with two modes:

- `fixed` uses the sites and magazines exactly as written. This is the default, and every older scenario and the sealed gauntlet use it, so they are bit-identical.
- `ratio` sizes interceptors, launchers, guns and jammers to the raid. The `saturation_*` scenarios use it.

Defaults under `ratio`: 2 interceptors per threat (decoys count as threats), 4-round launchers with 5 reloads each, 30 gun rounds per threat on 252-round guns, 1 jammer per 40 threats. Sources are in [docs/CALIBRATION.md](docs/CALIBRATION.md#defence-sizing-ratios-defense_scaling). The 2-per-threat figure follows Ukrainian reporting of 2-3 interceptors launched per Shahed, 30 rounds follows Gepard crews' 20-40 rounds per Shahed, and the launcher size and reload count follow the FS-LIDS 4-pack and a UAE foreign-military-sale case of 240 Coyotes for 10 systems. The launcher reload time (120 s), jammer density and caps are my assumptions.

| Raid | Interceptors (launchers) | Guns (ready rounds) | Jammers |
|---|---|---|---|
| 30 | 44 (2) | 4 (1,008) | 1 |
| 60 | 96 (4) | 8 (2,016) | 2 |
| 120 | 192 (8) | 15 (3,780) | 3 |

```yaml
defense_scaling:
  mode: ratio                # fixed = use the sites exactly as written
  interceptors_per_threat: 2.0
  count_decoys: true
  gun_rounds_per_threat: 30
  reloads_per_launcher: 5
  launcher_reload_s: 120
```

```sh
.venv/bin/sim inventory scenarios/saturation_60.yaml     # print the resolved inventory
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1 \
    --set defense_scaling.interceptors_per_threat=1.0 --set defense_scaling.count_decoys=false
```

## What worked

**The defense runs out of ammo, not out of sensors.** With the old fixed inventory (4 interceptors, 2 guns), both guns empty their ready magazines and all four interceptor rails get used at every raid size of 30, 60 and 120 drones. The share of the raid shot down drops from 36% to 10%, and the share of base value destroyed climbs from 14% to 35%. Jamming takes out most radio-controlled FPVs, but fiber-optic FPVs and anti-jam strike drones fly straight through ([fixed-inventory report](runs/m5_scale/REPORT_fixed_inventory.md)).

**Sizing the defense to the raid helps a lot, and still doesn't fix it.** With the ratio defaults, the paired drop in base value destroyed against the fixed inventory is 0.059 [0.049, 0.070] at 30 drones, 0.067 [0.048, 0.086] at 60 and 0.100 [0.080, 0.120] at 120, and the share shot down rises from 0.36 / 0.19 / 0.10 to 0.66 / 0.50 / 0.36. But at 120 drones Red still destroys 0.245 of the base. The guns fire 100% of their rounds at 60 and 120 drones even with 2,016 and 3,780 of them. Interceptors are capped by launcher reload, not by inventory: at 120 drones every seed launches exactly 64 of 192, which hangs on my assumed 120 s reload. It also costs a lot: munitions spent go from $1.05M to $3.2M / $6.8M / $11.3M, and Blue dollars spent per Red dollar shot down get worse (7.4 / 9.0 / 8.5 versus 4.1 / 2.8 / 1.9). At 60 drones, going from 1 to 2 interceptors per threat doesn't move base damage measurably (+0.007 [-0.016, +0.030]) ([runs/m5_scale/REPORT.md](runs/m5_scale/REPORT.md)).

<p align="center">
  <img src="docs/assets/ratio-vs-fixed.png" width="860" alt="Fixed inventory versus raid-sized inventory for 30, 60 and 120 drone raids">
</p>

<p align="center">
  <img src="docs/assets/raid-size-outcome.png" width="860" alt="Raid size vs base damage, strike leak and fraction shot down for 30, 60 and 120 drone raids">
</p>

**Passive defense pays off when Red goes after command and power.** In a raid aimed at the command post, generators and comms, camouflage, decoy buildings, dispersal and hardening cut the chance of losing primary command by 35 points and base power by 12 points, and cut structure losses by about $2.3M. The catch: camouflaged targets get picked out later, so more strikes reach the site envelope before they're engaged ([runs/m5_fob_eval/REPORT.md](runs/m5_fob_eval/REPORT.md)).

<p align="center">
  <img src="docs/assets/passive-defense-decap.png" width="760" alt="Paired differences for passive defense and siting in the decapitation raid">
</p>

**Modeling the base changes the answer.** On the same raid and seeds, the detailed base loses far fewer key sites than a bare set of points (site damage down 0.23 in the mixed raid, 0.40 in the decapitation raid), because buildings absorb strikes. Count what those buildings, fuel and generators cost, though, and the cost-exchange ratio roughly doubles. Re-siting the guns around buildings that block their view cuts the strike leak by 10 points in the mixed raid.

**The red team learned something real, on its own terms.** Over seven generations the held-out score rose from 0.570 to 0.692. The champion splits the raid: high strikers go for the radar while low FPV quads go for the launcher and route around the gun's valley coverage ([runs/m2_gauntlet/REPORT.md](runs/m2_gauntlet/REPORT.md)).

<p align="center">
  <img src="docs/assets/gauntlet-generations.png" width="760" alt="Held-out red score by generation with 95% confidence intervals and promotions">
</p>

## What didn't

**PPO evasion is a negative result.** A PPO agent trained to add evasive moves on top of the scripted attack was worse than the simple scripted weave: held-out red score −0.321 [−0.393, −0.249]. It learned to spend less time under fire by giving up the strike. The training curve never climbed above where it started. The scripted weave itself was no better than flying straight (−0.010 [−0.058, 0.038]) ([runs/m4/REPORT.md](runs/m4/REPORT.md)).

**The champion's edge doesn't survive a defense that adapts.** An Optuna-tuned Blue commander, using the same sites and magazines and only changing siting, weapon control and jamming, cut the champion's score by −0.101 [−0.159, −0.043] and didn't hurt the original plan. The champion's lead over the first generation fell from 0.122 to 0.006, which is noise.

<p align="center">
  <img src="docs/assets/adaptive-blue.png" width="760" alt="Champion and Gen-1 scores under baseline and adapted Blue doctrine">
</p>

**It doesn't survive the realistic base either.** On the detailed base the champion scores slightly *worse* than the first generation (−0.026 [−0.049, −0.003]). Part of its gauntlet gain was also just more drones: two extra FPVs, 33% more cost, and the score doesn't penalize cost. Each individual promotion was marginal. The lesson I took: re-test red-team champions every time the defense or the base model changes.

**Things I know are rough.** EKF uncertainty is drawn as circles, not ellipses, in the viewer. Gun reload time and several airframe limits are assumptions. Some benchmarks during the base work were measured on a busy machine.

## Quick reference

Values the sim uses, from [docs/CALIBRATION.md](docs/CALIBRATION.md) (which has the sources and marks the assumptions). Class values from open reporting, not specific units.

| Platform | Speed | Warhead | Other | Cost used |
|---|---|---|---|---|
| Shahed-136-class strike drone | 180 km/h cruise, about 90 m/s (325 km/h) in the dive | 50 kg | GNSS + INS, anti-jam antenna, no seeker; high (2.4 km ASL) or low (120 m AGL) | $50k |
| Gerbera-class decoy | 160 km/h max | none | radar reflector, larger return than a Shahed | $10k |
| FPV quad, RF link | 150 km/h max (110 cruise) | 1.5 kg | 8 min flight; link loss drops it after a 1.5 s failsafe | $500 |
| FPV quad, fiber-optic | 33 m/s max (120 km/h; spool drag is an assumption) | as RF FPV | jamming can't cut the link | not separately set |
| Lancet-class loitering munition | 95 km/h cruise, about 300 km/h in the dive | 3 kg | 40 min endurance | $35k (assumption) |
| Coyote-class interceptor (Blue) | 160 m/s (575 km/h) | not modelled in detail | about 12 km reach, 4-round launchers; g-limit is an assumption | $100k |
| 35 mm revolver gun (Blue) | 1,050 m/s muzzle velocity | 152 tungsten sub-projectiles per airburst round | 252 ready rounds, 10-round bursts, 300 s reload (assumption), fires inside 2 km at small drones | $1,290 per round |

## Headline numbers

| Result | Value (95% CI) | Report |
|---|---|---|
| Base value destroyed, 30 / 60 / 120 drones, raid-sized defense | 0.083 [0.074, 0.092] / 0.175 [0.155, 0.196] / 0.245 [0.228, 0.261] | [m5_scale](runs/m5_scale/REPORT.md) |
| Base value destroyed, same raids, fixed inventory | 0.142 [0.135, 0.149] / 0.242 [0.233, 0.251] / 0.345 [0.338, 0.352] | [m5_scale](runs/m5_scale/REPORT.md) |
| Raid-sized minus fixed, base value destroyed | −0.059 [−0.070, −0.049] / −0.067 [−0.086, −0.048] / −0.100 [−0.120, −0.080] | [m5_scale](runs/m5_scale/REPORT.md) |
| Share of raid shot down, raid-sized vs fixed | 0.66 / 0.50 / 0.36 vs 0.36 / 0.19 / 0.10 | [m5_scale](runs/m5_scale/REPORT.md) |
| Guns fired / ready rounds, raid-sized (30 / 60 / 120) | 0.98 / 1.00 / 1.00 (fixed: 1.00 at every size) | [m5_scale](runs/m5_scale/REPORT.md) |
| Passive defense, primary command loss (decapitation raid) | −0.35 [−0.47, −0.23] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| Re-siting, site strike leak (mixed raid) | −0.100 [−0.129, −0.071] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| Red-team held-out score, gen 1 → champion | 0.570 → 0.692 [0.649, 0.734] | [m2_gauntlet](runs/m2_gauntlet/REPORT.md) |
| Adaptive Blue vs champion | −0.101 [−0.159, −0.043] | [m4](runs/m4/REPORT.md) |
| Champion − gen 1 on the detailed base | −0.026 [−0.049, −0.003] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| PPO evasion − scripted | −0.321 [−0.393, −0.249] | [m4](runs/m4/REPORT.md) |
| Kernel speed, 64 / 128 / 256 entities | 8.3× / 4.9× / 2.7× real time, one core | [m5_scale](runs/m5_scale/REPORT_fixed_inventory.md) |

## Running it

Everything runs inside the checked-in `.venv`, never global Python.

```sh
uv venv .venv --python 3.13
uv pip install --python .venv -e ".[dev]"      # add ",rl" for the PPO work

.venv/bin/pytest -q && .venv/bin/lint-imports  # V&V, contracts, truth isolation
.venv/bin/sim run scenarios/fob_m5.yaml --seed 8 --record
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1
.venv/bin/sim redteam --generations 8 --tier 3 && .venv/bin/python scripts/m2_report.py

# raid-size study: raid-sized defense vs the fixed inventory
for arm in ratio fixed; do .venv/bin/python scripts/m5_scale_eval.py --seeds 30 --arm $arm --out runs/m5_scale/eval_$arm.jsonl; done
.venv/bin/python scripts/m5_ratio_report.py
```

Viewer:

```sh
cd viewer && npm install && npm run dev
# http://127.0.0.1:5173/?run=m5_base/replay_fob&mode=cine&cam=base   (V / S / C switch views)
# 120-drone raid: .venv/bin/python scripts/m5_scale_record.py   (from the repo root), then
# http://127.0.0.1:5173/?run=m5_scale/replay_sat120&mode=split&cam=raid&wide=122
npm test
```

The full command list for every stage (PPO training, adaptive Blue, base comparisons, resumable 1080p60 video export) is in [AGENTS.md](AGENTS.md). The design spec is [SPEC.md](SPEC.md) and the viewer has its own [README](viewer/README.md). The 120-drone MP4 is committed (59 MB); other large binaries and raw replays stay out of git. Reports, summaries and replays are committed under `runs/`.

## Layout

| Path | What |
|---|---|
| `src/cuas_sim/core/` | WorldState, 50 Hz engine, seeded random streams |
| `src/cuas_sim/platforms/`, `systems/` | Airframes, sensors, tracker, guidance, EW, endgame, the base model |
| `src/cuas_sim/policies/`, `command/` | Red tactics, Blue mission command |
| `src/cuas_sim/red_team/` | Gauntlet runner, after-action reports, strategy agent |
| `src/cuas_sim/rl/` | PettingZoo environment and PPO trainer |
| `scenarios/` | Baseline, base, saturation and sealed gauntlet scenarios |
| `viewer/` | Three.js replay viewer and video export |
| `runs/` | Reports, charts and replays for each stage |
| `docs/CALIBRATION.md` | Every calibrated parameter with its source |

## Model Validity Envelope

What the model does not do, printed in every report:

1. 3-DOF point-mass flight with autopilot lag. No 6-DOF aerodynamics, stall or spin.
2. Analytic radar clutter. No coherent multipath over rough ground.
3. Analytic EO/IR and passive ESM. No computer-vision sensing.
4. Discrete 50 Hz closest-approach checks, not a continuous-time event queue.
5. Terrain tiles are coarse compared with drones flying 20–80 m above the ground.

Plus, for the calibrated raids: parameters are open-source class values with some marked assumptions, Red raids are scripted, Blue has no human operator overload, and there's one fictional base laydown.
