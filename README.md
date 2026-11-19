# cuas-sim

A drone-swarm-versus-air-defense simulator, built to find out which attacks and defenses actually hold up.

Red flies Shahed-class strike drones, decoys, Lancet-class loitering munitions and FPV quads at a fictional forward operating base in mountain terrain. Blue defends it with a radar, cameras, jammers, a 35 mm airburst gun and Coyote-class interceptors. Everything runs at 50 Hz in a headless Python kernel, and a Three.js viewer replays the telemetry. An automated red team keeps trying to beat the defense, and an adaptive commander keeps trying to beat the red team.

**All numbers below are simulated. They are comparative evidence under stated assumptions, not proof of how a real engagement would go.** Every report prints the Model Validity Envelope (summarized at the bottom) so the limits travel with the results.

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

## What worked

**The defense runs out of ammo, not out of sensors.** Against calibrated saturation raids of 30, 60 and 120 drones, both guns empty their ready magazines and all four interceptor rails get used at every raid size. The share of the raid shot down drops from 36% to 10%, and the share of base value destroyed climbs from 14% to 35%. Jamming takes out most radio-controlled FPVs, but fiber-optic FPVs and anti-jam strike drones fly straight through, and at 120 drones almost every decoy survives because there's nothing left to shoot at them ([runs/m5_scale/REPORT.md](runs/m5_scale/REPORT.md)).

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

## Headline numbers

| Result | Value (95% CI) | Report |
|---|---|---|
| Base value destroyed, 30 / 60 / 120 drone raids | 0.142 / 0.242 / 0.345 | [m5_scale](runs/m5_scale/REPORT.md) |
| Share of raid shot down, 30 / 60 / 120 | 0.36 / 0.19 / 0.10 | [m5_scale](runs/m5_scale/REPORT.md) |
| Gun magazine and interceptor rails used | 100% at every raid size | [m5_scale](runs/m5_scale/REPORT.md) |
| Passive defense, primary command loss (decapitation raid) | −0.35 [−0.47, −0.23] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| Re-siting, site strike leak (mixed raid) | −0.100 [−0.129, −0.071] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| Red-team held-out score, gen 1 → champion | 0.570 → 0.692 [0.649, 0.734] | [m2_gauntlet](runs/m2_gauntlet/REPORT.md) |
| Adaptive Blue vs champion | −0.101 [−0.159, −0.043] | [m4](runs/m4/REPORT.md) |
| Champion − gen 1 on the detailed base | −0.026 [−0.049, −0.003] | [m5_fob_eval](runs/m5_fob_eval/REPORT.md) |
| PPO evasion − scripted | −0.321 [−0.393, −0.249] | [m4](runs/m4/REPORT.md) |
| Kernel speed, 64 / 128 / 256 entities | 8.3× / 4.9× / 2.7× real time, one core | [m5_scale](runs/m5_scale/REPORT.md) |

## Running it

Everything runs inside the checked-in `.venv`, never global Python.

```sh
uv venv .venv --python 3.13
uv pip install --python .venv -e ".[dev]"      # add ",rl" for the PPO work

.venv/bin/pytest -q && .venv/bin/lint-imports  # V&V, contracts, truth isolation
.venv/bin/sim run scenarios/fob_m5.yaml --seed 8 --record
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1
.venv/bin/sim bench

.venv/bin/sim doe --out runs/m1_doe                               # tactic trade study
.venv/bin/sim redteam --generations 8 --tier 3 && .venv/bin/python scripts/m2_report.py
.venv/bin/python scripts/m5_scale_eval.py --seeds 30 --workers 8  # raid-size sweep
.venv/bin/python scripts/m5_scale_report.py
```

Defence ratios. The saturation scenarios size Blue to the raid with a `defense_scaling` block: 2 interceptors per
threat, 30 gun rounds per threat, decoys counted as threats. The defaults and their sources are in
[docs/CALIBRATION.md](docs/CALIBRATION.md#defence-sizing-ratios-defense_scaling). Change any ratio in the scenario
YAML, or on the command line with `--set` (works with `sim run`, `sweep`, `bench`, `inventory` and
`scripts/m5_scale_eval.py`):

```sh
.venv/bin/sim inventory scenarios/saturation_60.yaml                      # print the resolved inventory
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1 \
    --set defense_scaling.interceptors_per_threat=1.5 --set defense_scaling.count_decoys=false
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1 --set defense_scaling.mode=fixed   # old fixed laydown
```

```yaml
defense_scaling:
  mode: ratio                # fixed = use the sites exactly as written
  interceptors_per_threat: 2.0
  count_decoys: true
  decoy_weight: 1.0
  gun_rounds_per_threat: 30
  rails_per_launcher: 4
  reloads_per_launcher: 5
  launcher_reload_s: 120
  max_guns: 16
```

Viewer:

```sh
cd viewer && npm install && npm run dev
# http://127.0.0.1:5173/?run=m5_base/replay_fob&mode=cine&cam=base   (V / S / C switch views)
# 120-drone raid: (cd .. && .venv/bin/python scripts/m5_scale_record.py)   # median-damage seed -> runs/m5_scale/replay_sat120
# http://127.0.0.1:5173/?run=m5_scale/replay_sat120&mode=split&cam=raid&wide=122   (wide raid shot until t=122, then the base)
npm test
```

The full command list for every stage (PPO training, adaptive Blue, base comparisons, resumable 1080p60 video export) is in [AGENTS.md](AGENTS.md). The design spec is [SPEC.md](SPEC.md) and the viewer has its own [README](viewer/README.md). MP4s and large binaries stay out of git; reports, summaries and replays are committed under `runs/`.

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
