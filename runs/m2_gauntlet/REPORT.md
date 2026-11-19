# M2 Gauntlet — autonomous Red strategy loop (Tier 3 Boss)

Generated 2026-11-19 03:58 EST (America/Toronto). Loop start git SHA `25c09b0`.

## Model Validity Envelope

Model Validity Envelope (SPEC §8.4)
-----------------------------------
(1) 3-DOF point-mass + actuator/autopilot lag (no 6-DOF aero / stall / spin).
(2) Analytical 1/R^3 clutter + bounded grazing factor (no coherent two-ray rough-surface multipath).
(3) Analytical EO/IR & passive ESM (no computer-vision / pixel sensing).
(4) Discrete-time 50 Hz swept-segment CPA (no continuous-time event queue).
(5) DEM resolution vs. flight AGL caveat: parametric / 30 m tiles are coarse relative to 20–80 m AGL NOE.

Results are comparative evidence under these sensor, kinematic, and doctrinal assumptions —
not unqualified proof, and not "emergence from physics alone."


## Protocol

- Budgets: {'n_tune_trials': 10, 'n_dev_seeds': 3, 'n_dev_eval_seeds': 6, 'n_heldout_seeds': 20}; Dev suite = 3 Blue orders, sealed Held-Out = 4 Blue orders (different terrain seed/roughness, larger site jitter, Tier-3 epistemic dicts). Held-Out seeds come from a sealed base inside the runner and are identical every generation (CRN).
- Each generation: contract gate (<2 s) → CRN Optuna tuning over the candidate's declared ranges on Dev → Dev eval (writes the only AAR the agent sees) → sealed Held-Out eval.
- Promotion: paired mean difference vs the champion on the identical Held-Out (order, seed) grid > 0. The paired 95% CI is reported; a promotion whose CI includes 0 is *not* statistically significant.
- Strategy agent: deterministic rule-based (`red_team/strategy_agent.py`), not an LLM. It reads the champion's Dev `aar.json`, ranks a fixed catalogue of structural mutations by diagnosed failure mode, writes `scenarios/candidates/genNN_*.yaml` only.

## Per-generation results (Held-Out Boss)

| Gen | Candidate (mutation) | Cost | Held-Out score [95% CI] | DAL destroyed | Worst Blue order | Dev score | Δ vs champion [95% CI] | Promoted |
|---|---|---|---|---|---|---|---|---|
| 1 | gen01_naive_highdive | 36000 | 0.570 [0.518, 0.623] | 0.377 | t3_ho_d 0.505 | 0.503 | — | yes |
| 2 | gen02_retarget_second_strike_launcher | 36000 | 0.533 [0.475, 0.592] | 0.329 | t3_ho_a 0.472 | 0.558 | -0.037 [-0.102, +0.028] | no |
| 3 | gen03_reroute_around_shorad | 36000 | 0.507 [0.456, 0.558] | 0.315 | t3_ho_a 0.479 | 0.423 | -0.063 [-0.128, +0.002] | no |
| 4 | gen04_add_fpv_quad_launcher | 42000 | 0.575 [0.533, 0.618] | 0.419 | t3_ho_b 0.530 | 0.500 | +0.005 [-0.060, +0.070] | yes |
| 5 | gen05_reroute_around_shorad | 42000 | 0.631 [0.587, 0.675] | 0.464 | t3_ho_d 0.599 | 0.616 | +0.055 [+0.002, +0.109] | yes |
| 6 | gen06_add_fpv_quad_launcher | 48000 | 0.692 [0.649, 0.734] | 0.519 | t3_ho_b 0.654 | 0.655 | +0.061 [+0.003, +0.119] | yes |
| 7 | gen07_switch_one_strike_low | 48000 | 0.538 [0.484, 0.591] | 0.427 | t3_ho_c 0.459 | 0.505 | -0.154 [-0.224, -0.085] | no |

![generations](generations.png)

Champion: generation 6 — Held-Out 0.692 vs Gen-1 0.570.

## Held-Out loss breakdown per generation

| Gen | SHORAD | INTERCEPTOR | CFIT | ENERGY | WARHEAD_EXPENDED | SURVIVED |
|---|---|---|---|---|---|---|
| 1 | 0.19 | 0.05 | 0.00 | 0.00 | 0.73 | 0.03 |
| 2 | 0.17 | 0.10 | 0.00 | 0.00 | 0.70 | 0.03 |
| 3 | 0.28 | 0.04 | 0.00 | 0.00 | 0.60 | 0.08 |
| 4 | 0.28 | 0.04 | 0.03 | 0.00 | 0.57 | 0.10 |
| 5 | 0.23 | 0.05 | 0.01 | 0.00 | 0.59 | 0.12 |
| 6 | 0.24 | 0.04 | 0.00 | 0.00 | 0.60 | 0.11 |
| 7 | 0.24 | 0.05 | 0.14 | 0.00 | 0.46 | 0.11 |

## Champion lineage (what changed)

gen01 `initial` (0.570, cost 36000) → gen04 `add_fpv_quad_launcher` (0.575, cost 42000) → gen05 `reroute_around_shorad` (0.631, cost 42000) → gen06 `add_fpv_quad_launcher` (0.692, cost 48000)

Champion `gen06_add_fpv_quad_launcher` (cost 48000 of the 50,000 Tier-3 budget; Gen-1 spent 36000). Its tuned parameters: `{"s1_az": 230.29943787388052, "s1_dogleg": -340.96563163638706, "s1_delay": 7.922879751126302, "cruise_alt": 1189.351638258096, "dive_commit": 0.6535433831297781, "fw_speed": 35.9157125292166, "s2_az": 235.21291905639598, "s2_dogleg": -105.25569328136817, "s2_delay": 7.726381261364554, "q1_az": 186.0031276019147, "q1_dogleg": 61.26170804592584, "q1_delay": 7.670188086822204, "q1_alt": 88.93908018853794, "quad_speed": 29.919649475168537, "q2_az": 181.70944678732627, "q2_dogleg": -13.729439323408485, "q2_delay": 7.0047215409754315, "q2_alt": 58.86007907871588}`.

## Caveats (read before citing these numbers)

- Comparative evidence only, under the Validity Envelope above; not proof of real-world tactic efficacy.
- The Held-Out score rise is partly force mix, not just tactics: the champion fields two extra FPV quadcopters (+33% Red cost, still within the suite budget). `red_score` does not penalise cost.
- Each promotion's paired 95% CI lower bound sits within ~0.003 of zero (gen04 straddles 0); with 80 Held-Out episodes per generation, individual steps are marginal, though the cumulative gen01→champion gain is larger than either CI half-width.
- Promotion re-uses the same sealed Held-Out grid every generation, so repeated selection on it carries some selection bias (the agent never sees it, but the harness selects on it).
- The strategy agent is a deterministic rule-based mutation catalogue, not an LLM; tuning budget is 10 Optuna trials per generation.
- The two replays are single episodes (same sealed Held-Out Boss order + seed). One episode is not representative; check each replay's `aar.json` before narrating it as better or worse.


## Artifacts

- `leaderboard.jsonl` (95% CI, worst-case Blue, git SHA, replay pointer, tuned params), `summary.json`
- `genNN/aar.json` (agent-visible Dev AAR), `genNN/tune.json` (every trial), `genNN/contract_gate.json`, `genNN/sealed_heldout/` (never shown to the agent)
- Replays (50 Hz telemetry for the M3 viewer): `runs/m2_gauntlet/replays/gen01`, `runs/m2_gauntlet/replays/champion`
- `champion_plan.yaml`, `readonly_proof.txt`, `kernel_diff_proof.txt`, `loop.log`
