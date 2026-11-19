# cuas-sim — Master Living Specification

> Saved verbatim from the user's specification (sections 1–12), with Markdown tables, equations and code blocks restored from the pasted text.

## 1. Mission, Scientific Claims & Scope Boundaries

### 1.1 Core Objective

Build a fast, modular, open-source engagement-level constructive simulator for testing, evolving, and validating tactical hypotheses for a mixed Red unmanned swarm (ISR/relay, strike, bait/decoy; fixed-wing and quadcopter, extensible to UGVs) against a Blue layered air defense (Pulse-Doppler radar, passive RF ESM, short-range EO/IR, directional comms/GNSS jamming, boost/sustain interceptor drones, and SHORAD programmable airburst guns) in mountain terrain.

The project delivers three tightly coupled capabilities:

- **Scientifically Defensible Trade Studies:** Comparative evaluation of tactical doctrines and force mixes across both aleatory seed sweeps and epistemic parameter uncertainty, benchmarked against analytic defense M&S references.
- **Automated AI Red-Teaming Gauntlet:** A standardized 3-Tier Defense Gauntlet (with sealed held-out Blue defenses) where an AI strategy agent proposes hierarchical Red tactics, delegates continuous parameter tuning to a local optimizer, diagnoses failures via structured Kill-Chain After-Action Reports (AARs), and evolves strategies that generalize beyond any single Blue layout.
- **Decoupled Three.js Tactical & Cinematic Studio:** A standalone vanilla Three.js + TypeScript web replay studio that renders any 50 Hz telemetry run in both Engineering/C2 Mode (NATO APP-6/MIL-STD-2525 symbology, viewshed shadows, EKF tracks, comms links) and Cinematic Mode (PBR .glb assets, atmospheric mountain haze, trails, physically triggered explosions, deterministic 60 FPS video export).

### 1.2 Scientific Validity Framing (Mandatory)

Never claim that simulated outcomes are unqualified "proof" or that scripted tactics "emerge purely from physics."

All generated reports, plots, and README conclusions MUST frame results as comparative evidence under stated sensor, kinematic, and doctrinal assumptions, and MUST print the active Model Validity Envelope (Section 8.4).

### 1.3 Scale, Language & Realistic Performance Targets

- **Scenario Design Scale:** Flagship engagements target $\le 20$ active moving entities for readability and debugging.
- **Slot Pool Capacity:** Preallocate `MAX_SLOTS = 64` in `WorldState` (absorbing static base sites, interceptor magazine slots, Red platforms, and future saturation studies at negligible per-step overhead).
- **Core Language:** Pure Python 3.12+ with vectorized NumPy (optional Numba `@njit` on hot kernels only after profiling). All commands MUST execute inside the checked-in `.venv` environment—never install into global Python.
- **Realistic Throughput KPIs:**
  - Single-core pure-NumPy step speed at $N \le 64$ (50 Hz physics, 85 s = 4,250 steps) is expected in the 20×–80× real-time range (~1–4 s per episode) and MUST be formally benchmarked in Milestone 0.
  - Primary performance metric is multi-core parallel sweep throughput (embarrassingly parallel across seeds via `ProcessPoolExecutor`), targeting 200 episodes in under 60 seconds on 8 CPU cores with telemetry logging disabled.

### 1.4 Fidelity Floor vs. Ceiling

| Strictly In Scope (Fidelity Floor) | Explicitly Out of Scope (Fidelity Ceiling) |
|---|---|
| Precomputed 2D DEM viewsheds & traversability grids + terrain roughness | Per-tick 3D mesh ray-marching |
| Analytical Radar ($1/R^4$ target, $1/R^3$ clutter patch, bounded grazing fading, aspect RCS, rotor micro-Doppler, closed-form Swerling-1 $P_d$, Poisson false plots) | Pulse-level IQ waveform simulation, full coherent two-ray rough-surface ray-tracing, or Marcum $Q$ integration |
| Vectorized Constant-Velocity EKF + $M$-of-$N$ confirmation + sampled C2 latency | Particle filters or full Multi-Hypothesis Tracking (MHT) inside the inner loop |
| Analytical Blue Passive RF ESM ($1/R^2$ bearing) + short-range Blue EO/IR + Red EO/IR CEP | Computer vision, in-loop pixel rendering, or ML object detection |
| 3-DOF fixed-wing (with actuator lag + CFIT), anisotropic quadcopter (with attitude lag + CFIT), boost/sustain AIR_INTERCEPTOR (with autopilot lag), and UGV hook | Full 6-DOF CFD aerodynamics, inner PID actuator loops, or multi-instance SITL |
| Separate ownship nav_state with seeded GNSS drift random walk + Friis comms graph | Full RF packet-level network simulation (ns-3 / Sionna) |
| Continuous swept-segment CPA (HIT_TO_KILL, PROX_FRAG, geometric SHORAD AIRBURST_SUBMUNITION), terminal seeker measurement/association, Hopkinson-Cranz blast | Arbitrary oversized kill spheres or instant truth-access seeker locks |
| Mission Command (pre-battle operational plans + autonomous subordinate fire control + rare high-latency Command by Negation) | Real-time per-shot RTS command menus |

## 2. Core Architectural Contracts & Invariants

### 2.1 Own the Loop; Borrow Leaf Libraries Only

Build the compact simulation kernel and data contracts in-house. Never import a monolithic simulation engine that owns the stepping loop. Import only stateless leaf libraries (numpy, scipy, pydantic, pyarrow, rasterio, optuna/cma, pytest, import-linter, and optional offline stonesoup metrics).

### 2.2 Canonical Update Order & 1-Tick Latency Convention

Every 50 Hz physics tick ($\Delta t = 0.02\text{ s}$) MUST execute strictly in this sequence, with double-buffered / previous-tick perception so no consumer reads same-tick ground truth:

1. **Sensors & Passive Receivers (`sensors`)** — Evaluates radar scans (1–5 Hz), Poisson false plots, Blue passive ESM, Blue/Red EO/IR, and Red RWR against state at $t$; writes raw noisy detections to pending measurement buffers.
2. **Comms & EW Propagation (`comms_ew`)** — Updates $N \times N$ directed comms link adjacency (5 Hz), delivers queued messages whose transmission delay has elapsed, and updates GNSS jammer exposure on each platform's nav_state.
3. **Trackers & Team Tactical Picture (`tracker`)** — Advances Blue/Red CV-EKF tracks, runs $M$-of-$N$ confirmation, coasts/drops missed tracks, and publishes the updated perceived tactical picture for the next decision tick.
4. **C2 & Automated Fire Control (`command`)** — Processes any delayed CommandByNegation orders whose human cognitive latency has elapsed; runs Blue automated layered fire control (WCS, DAL threat scoring, SHORAD/launcher assignment) using strictly the buffered perceived tactical picture.
5. **Local Autonomous Policies (`policies`)** — At 10 Hz (every 5th physics tick), evaluates active Red/Blue local policies using strictly ownship nav_state + perceived observation tables; outputs platform-agnostic tactical intent.
6. **Platform Physics, Wind & CFIT (`platforms`)** — Steps 50 Hz kinematics (fixed-wing, quadcopter, interceptor, UGV) with wind/turbulence, terrain-following controllers, actuator/autopilot lags, and energy burn; triggers CFIT loss if $z \le \text{terrain}(x, y)$.
7. **Swept-Segment CPA Endgame & Blast (`endgame`)** — Evaluates continuous swept CPA between $[t, t+\Delta t]$ for HIT_TO_KILL, PROX_FRAG, AIRBURST_SUBMUNITION, and Hopkinson-Cranz base asset damage; marks destroyed slots and emits combat events.
8. **Telemetry Capture (`telemetry`)** — Appends full 50 Hz state to an in-memory typed ring/column buffer (no-op when `record_telemetry=False` during batch sweeps); flushed once to Parquet/JSON at episode termination.

### 2.3 Structural & Runtime Truth Isolation

- **Structural Gate (import-linter):** Configure a forbidden-import contract in `pyproject.toml` prohibiting `cuas_sim.policies.*` and `cuas_sim.command.blue_fire_control` from importing `cuas_sim.core.state.WorldState`.
- **Ownship Nav Separation:** Local drone observations read `nav_state` (drifted position/velocity estimate), never ground truth pos/vel.
- **Unified Engagement Gate:** The function `can_engage(effector_state, track_state, defense_order, terrain) -> GateResult` is the single source of truth called identically by observation builders, automated fire control, and reward/metric calculators.

### 2.4 Coordinate Frame, Yaw Convention & glTF Basis Transform

- **Core World Frame:** Right-handed local ENU (+X = East, +Y = North, +Z = Up, meters).
- **Locked Yaw Convention:** $\psi = 0\text{ rad}$ points +East (+X), increasing counter-clockwise toward +North (+Y). Local body frame is +X_body = Forward, +Y_body = Left, +Z_body = Up.
- **Three.js / glTF Basis Conversion:** Applied strictly inside `viewer/src/loaders/coords.ts` using the proper right-handed rotation matrix $B \in SO(3)$ ($\det B = +1$):

$$B = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & -1 & 0 \end{pmatrix}, \quad \mathbf{p}_{\text{3js}} = B \mathbf{p}_{\text{ENU}} = (x_{\text{east}},\; z_{\text{up}},\; -y_{\text{north}})^T$$

Orientation matrices/quaternions transform via $R_{\text{3js}} = B R_{\text{ENU}} B^T R_{\text{gltf\_align}}$, where $R_{\text{gltf\_align}}$ maps body +X_body forward onto the standardized .glb asset forward axis (+Z per glTF 2.0 spec, normalized once on asset ingest).

### 2.5 Determinism & Subsystem RNG Streams

Initialize a master `np.random.SeedSequence(master_seed)` and call `.spawn(k)` to assign independent `np.random.Generator(PCG64(...))` streams per subsystem: `radar`, `false_plots`, `comms_ew`, `gnss_drift`, `wind`, `c2_latency`, `endgame`, `intel_noise`, `policies`, and `terrain`.

- **Benefits:** Adding a random draw inside one module never perturbs unrelated subsystems, and paired tactic evaluations share Common Random Numbers (CRN) to sharply reduce estimator variance.
- **Determinism Contract:** Bit-exact logical reproducibility holds on pinned OS + Python + NumPy versions. Tests hash logical Parquet column values and sorted event payloads (never raw Parquet file bytes, which embed timestamps/writer metadata).

## 3. Environment, Terrain & Atmospheric Model

### 3.1 Unified TerrainProvider

All domains query one interface: `elevation(x, y) -> float`, `surface_normal(x, y) -> np.ndarray`, and `bounds() -> tuple`.

- **Parametric Mountain Generator (v1 DOE Default):** Generates valleys and ridges controlled by `ridge_x_m`, `ridge_height_m`, `valley_width_m`, `flank_slope`, `roughness_m` (multi-octave fractal/Perlin surface relief so smooth ridges do not over-generalize), and `terrain_seed` as explicit DOE factors.
- **GeoTIFF DEM Loader (rasterio):** Loads projected real-world elevation tiles. *Documented Limitation:* Standard 30 m Copernicus/SRTM tiles are Digital Surface Models (including canopy/structures) and are coarse relative to 20–80 m AGL flight; support optional high-resolution (5–10 m) local grids in the approach corridor.

### 3.2 Precomputed Map-Load Grids

Compiled once per terrain + static layout hash during `Scenario.compile()`:

| Precomputed Grid | Representation | Runtime Cost (50 Hz) |
|---|---|---|
| Static Viewshed Grid | `min_visible_alt[nx, ny]` (float32, meters ASL) per static radar, jammer, EO/IR, or SHORAD site, incorporating 4/3-Earth horizon ($R_h \approx 4.12(\sqrt{h_t}+\sqrt{h_r})\text{ km}$) and `sensor_mast_height_m` | $O(1)$ bilinear interpolation: visible iff $z_{\text{target}} \ge \text{min\_visible\_alt}(x, y)$ |
| Traversability Grid (UGV Hook) | `slope_deg[nx, ny]` (Sobel gradient) and `cost[nx, ny]` masked by wheeled/tracked climb limits | $O(1)$ hill-speed scaling & impassable-cliff masking; one-time 2D A* / Hybrid A* on macro route assignment |
| Dynamic Peer-to-Peer LOS | Vectorized 2D heightfield DDA sampled along mobile pairs at 5–10 Hz | Microseconds for active air/ground comms & ISR pairs |

### 3.3 Wind & Turbulence Model

Constant mean horizontal wind vector $\mathbf{w}_{\text{mean}}$ (configurable per scenario / DOE factor) plus a seeded Ornstein-Uhlenbeck / simplified Dryden turbulence gust vector $\mathbf{w}_{\text{gust}}(t)$ per active airborne entity.

Wind directly affects UAV groundspeed/crab angle, SHORAD projectile drift (creating ballistic lead error), and interceptor endgame miss distance.

## 4. Platform & Payload System (Multi-Domain Architecture)

Every entity binds one `@register_platform` mobility model and zero or more `@register_payload` modules. Policies issue platform-agnostic tactical intent (`desired_heading_rad`, `desired_alt_m`, `alt_mode [ASL|AGL]`, `desired_speed_mps`, `maneuver_mode`), enforced by each platform's physical envelope.

### 4.1 Platform Models (`@register_platform`)

**AIR_FIXED_WING (3-DOF Energy-Maneuverability + Actuator Lag):**

Specific energy & drag dynamics:

$$\dot{v} = \frac{T - D_0(v) - D_i(v, n)}{m} - g \sin\gamma, \quad D_0 \propto v^2, \quad D_i \propto \frac{n^2}{v^2}, \quad n = \frac{1}{\cos\phi}$$

- **Actuator & Rate Limits:** Bounded roll rate $|\dot{\phi}| \le \dot{\phi}_{\max}$, max load factor $n_{\max}$, first-order pitch-angle lag ($\tau_\gamma$) and throttle lag ($\tau_T$), coordinated turn rate $\dot{\psi} = \frac{g \tan\phi}{v}$, and speed envelope $[v_{\min}, v_{\max}]$.
- **Terrain-Following Controller & CFIT:** When flying in AGL mode, a lookahead height controller samples DEM elevation ahead along ground track (with optional DEM/altimeter error) and commands bounded climb rate. No artificial altitude clamping: if $z \le \text{terrain}(x, y)$, the entity immediately suffers a CFIT loss event.

**AIR_QUADCOPTER (Anisotropic 3-DOF Multirotor + Attitude Lag):**

- **Anisotropic Acceleration Limits:**
  - Horizontal acceleration tilt-limited: $\|\mathbf{a}_{xy}\| \le g \tan\theta_{\max}$.
  - Upward vertical acceleration thrust-to-weight limited: $a_z \le (T/W_{\max} - 1) g$.
  - Downward descent acceleration bounded near $g$ (with configurable descent rate limit for vortex-ring avoidance).
- **Attitude Lag & Power:** First-order tilt-attitude lag ($\tau_{\text{att}}$), quadratic aerodynamic drag, hover-dominant battery draw ($P \propto T^{3/2}$), lookahead terrain-following, and CFIT loss on terrain impact.

**AIR_INTERCEPTOR (Dedicated Kinetic/Warhead Interceptor Platform):**

- **Propulsion Phases:** Configurable boost phase (high thrust, short duration) followed by sustain or coast phase with aerodynamic drag decay and finite total impulse/battery.
- **Autopilot Lag & G-Limit:** First-order lateral acceleration autopilot lag $\tau_{\text{ap}}$ (critical driver of hit-to-kill miss distance) and airspeed-dependent maximum normal acceleration $a_{\max}(v) \le G_{\max} g$.
- **Guidance Modes:** Midcourse 3D Augmented Proportional Navigation ($N' \in [3, 5]$) driven strictly by Blue's EKF track; switches to onboard terminal seeker inside seeker range/FOV (Section 5.4).

**STATIC_SITE:** Fixed base assets (radars, SHORAD emplacements, launchers, jammers, bunkers) with `sensor_mast_height_m`, physical `bounding_radius_m`, and Hopkinson-Cranz vulnerability class.

**GROUND_WHEELED / GROUND_TRACKED (UGV Extension Hook — Activated in M4):** Clamps $z = \text{elevation}(x, y) + h_{\text{chassis}}$, orients roll/pitch to `terrain.surface_normal(x, y)`, integrates 2D bicycle (wheeled) or differential-drive (tracked) dynamics with speed scaled by `cost[nx, ny]`, and uses 2D A* over `cost[nx, ny]` for macro valley waypoints.

### 4.2 Modular Payloads (`@register_payload`)

RADAR, PASSIVE_ESM, EO_IR, RWR, COMMS_TRANSCEIVER, COMMS_RELAY, EW_JAMMER (comms + GNSS), INTERCEPTOR_LAUNCHER, SHORAD_TURRET, WARHEAD (TNT-equivalent mass $W_{\text{kg}}$ + endgame model), and DECOY_RCS.

## 5. Sensing, EW, Navigation & Endgame Physics

### 5.1 Pulse-Doppler Radar, Clutter, Micro-Doppler & False Plots

Evaluated per scan interval (1–5 Hz) for targets above `min_visible_alt(x, y)`:

**Aspect-Dependent RCS ($\sigma$):** Base archetype RCS ($\approx 0.01\text{–}0.1\text{ m}^2$ for Group 1–2 drones; up to $0.5\text{ m}^2$ for DECOY_RCS) modulated by aspect angle relative to radar LOS.

**Range-Dependent Clutter & Grazing Multipath:**

$$\text{SNR} = \frac{K_{\text{radar}} \cdot \sigma(\theta_{\text{aspect}}) \cdot F_{\text{mp}}(\psi_g)}{R^4 \cdot \left(1 + \text{CNR}(R, h_{\text{AGL}})\right)}$$

- Inside the main-beam ground-clutter band ($h_{\text{AGL}} < h_{\text{clutter}}$), pulse-limited clutter power scales as $P_c \propto 1/R^3$ (so $\text{CNR} \propto 1/R^3$ within the illuminated patch, yielding realistic $1/R$ signal-to-clutter scaling rather than an AGL-only penalty).
- $F_{\text{mp}}(\psi_g)$ applies a bounded grazing-angle multipath fading/rough-surface factor (explicitly documented in the Validity Envelope as a lightweight proxy for coherent two-ray lobing).

**Doppler Notch + Rotor Micro-Doppler Floor:**

- Radial velocity $v_r = \frac{(\mathbf{p}_t - \mathbf{p}_r)\cdot \mathbf{v}_t}{\|\mathbf{p}_t - \mathbf{p}_r\|}$. If $|v_r| < v_{\text{notch}}$ inside ground clutter, apply clutter-rejection attenuation.
- For AIR_QUADCOPTER platforms, add a non-zero rotor micro-Doppler return floor ($\sigma_{\text{micro}}$) outside the zero-Doppler notch so hovering multirotors remain detectable and classifiable at moderate range rather than gaining an unrealistic invisibility exploit.

**Swerling-1 $P_d$ & Poisson False Plots:**

- Target detection probability: $P_d = P_{\text{fa}}^{1/(1+\text{SNR})}$.
- False Alarm Plots: Each scan generates $K_{\text{fa}} \sim \text{Poisson}(\lambda_{\text{fa}})$ clutter/noise false plots distributed across the radar's surveillance volume (concentrated in the clutter band), ensuring $M$-of-$N$ track confirmation performs real false-alarm rejection and can suffer clutter/decoy track confusion.

**Tracking & Sampled Kill-Chain Latency:**

- Vectorized Constant-Velocity EKF with Mahalanobis gating and $M$-of-$N$ confirmation.
- C2 classification and authorization latency is sampled per track from a positive distribution (e.g., $\text{LogNormal}(\mu, \sigma)$ clamped to realistic bounds), never a hard constant.
- **Episode Reset Rule:** All contact slots, track IDs, and covariances are zeroed deterministically on `reset()`.

### 5.2 Blue Passive Sensing (Symmetric EMCON Trade-Off)

To prevent radar-only blindness from making NOE trivially dominant:

- **PASSIVE_ESM (Blue):** Detects active Red COMMS_TRANSCEIVER / COMMS_RELAY emissions via one-way $1/R^2$ power + terrain viewshed, producing noisy bearing-only lines-of-bearing (and triangulated threat sectors if multiple receivers or cross-fixes exist). Forces Red to weigh comms/relay uptime against revealing its approach axis.
- **EO_IR (Blue Short-Range Optical & Red ISR):** Analytical slant-range, FOV, viewshed/LOS, and dwell-time detection model outputting noisy position tracks with range-dependent CEP error (zero computer vision).

### 5.3 Ownship Navigation State & GNSS Jamming Drift (v1)

Every mobile platform maintains `nav_state` separately from truth pos/vel.

- Under nominal GNSS, `nav_state` tracks truth with small bounded sensor noise.
- Inside an active Blue GNSS jammer cone/viewshed (above J/S threshold), `nav_state` accumulates a seeded random-walk position drift (proportional to $\sqrt{\Delta t}$ and INS drift rate), degrading waypoint following, increasing risk of ridge CFIT, and forcing autonomous drones to rely on terminal guidance or shorter comms-denied legs.

### 5.4 Terminal Seeker Measurement & Association Model

When an AIR_INTERCEPTOR enters seeker acquisition range ($R_{\text{seeker}}$) and gimbal FOV:

- The seeker does not read target ground truth. It generates noisy bearing/elevation/range-rate measurements for all visible entities inside its FOV cone, weighted by RCS/IR signature.
- An explicit nearest-neighbor / gated association rule locks onto the measurement closest to the midcourse EKF hand-off prediction. Tightly spaced high-RCS decoys or sharp break turns can legitimately pull lock off the intended strike drone.

### 5.5 Swept-Segment CPA Endgame & Hopkinson-Cranz Vulnerability

All kinetic intersections compute exact continuous swept-segment Closest Point of Approach (CPA) over $[t, t+\Delta t]$ to eliminate high-speed tunneling:

- **HIT_TO_KILL (Direct Contact):** Triggers only when $d_{\text{CPA}} \le r_{\text{body}, a} + r_{\text{body}, b}$ (actual wingspan/fuselage or structure radius, ~0.4–1.5 m for UAVs). Zero splash damage on near-misses.
- **PROX_FRAG (Directional Proximity Warhead):** Triggers only inside the directional fuze cone at CPA ($d_{\text{CPA}} \le r_{\text{fuze}}$). Kill/damage probability decays steeply with miss distance and relative velocity (high lethality inside ~1.5–3.0 m for small C-UAS warheads; outer zone inflicts partial HP/speed degradation).
- **AIRBURST_SUBMUNITION (SHORAD 30/35 mm AHEAD Turret):**
  - Turret slews with finite angular velocity + servo jitter toward the EKF ballistic lead point $\mathbf{p}_{\text{lead}} = \hat{\mathbf{p}} + \hat{\mathbf{v}} t_{\text{tof}} + \Delta\mathbf{p}_{\text{wind}}$ with ballistic angular dispersion $\sigma_{\text{disp}}$.
  - At programmed burst time $t_{\text{tof}}$, the burst ejects $N_{\text{sub}}$ tungsten submunitions across a forward dispersion cone of radius $r_{\text{cone}}$.
  - Compute expected fragment hits geometrically from fragment areal density at the target's true position $\mathbf{p}_{\text{true}}(t_{\text{tof}})$ inside the cone times target presented area $A_{\text{proj}}$:

$$\lambda = \rho_{\text{frag}}(\mathbf{p}_{\text{true}}, \mathbf{p}_{\text{burst}}) \cdot A_{\text{proj}}, \quad P_k = 1 - \exp(-\lambda)$$

  - *Analytic sanity check:* A $3g$ ($29.43\text{ m/s}^2$) lateral jink over a $3\text{ s}$ shell flight time produces $\frac{1}{2} a t^2 \approx 132.4\text{ m}$ of lead error—guaranteed clean miss outside the burst cone.

**Base Asset Vulnerability (Hopkinson-Cranz Scaling):**

For Red warheads of TNT-equivalent mass $W$ (kg) detonating at distance $R$ (m) from a Blue asset (on direct impact or short height-of-burst), compute Hopkinson-Cranz scaled distance:

$$Z = \frac{R}{W^{1/3}} \quad [\text{m}/\text{kg}^{1/3}]$$

Map $Z$ through an asset-class damage probit curve (`soft_radar_truck` vs. `hardened_command_bunker`), naturally separating a 2 kg FPV warhead from a 15 kg fixed-wing warhead. Binary HP kill serves as the simple fallback when probit params are omitted.

## 6. Mission Command, Economic Scoring & 3-Tier Red-Teaming Gauntlet

### 6.1 Mission Command & Command by Negation (Zero RTS Menus)

Commanders never micromanage individual shots or trajectories tick-by-tick:

**Pre-Engagement Operational Plans (Primary Lever before T = 0):**

- **BlueDefenseOrder:** Terrain siting of radar, passive ESM, EO/IR, EW jammer, SHORAD, and interceptor rails; Defended Asset List (DAL) weights; per-layer WCS (`WEAPONS_FREE`, `WEAPONS_TIGHT`, `WEAPONS_HOLD`); firing doctrine (Shoot-Look-Shoot, salvo cap, decoy-discrimination thresholds, EW priority).
- **RedStrikePlan:** Force mix within Red's strict cost budget, ingress waypoints/altitude bands, wave delays, target priorities, EMCON policy, and per-group local autonomy bindings—planned against noisy pre-mission intel on Blue site locations (Gaussian/circular error $\sigma_{\text{intel}}$).

**Autonomous Subordinate Execution (T >= 0):** Blue automated fire control and Red local drone policies execute continuously under standing orders.

**Command by Negation (Optional, High-Latency):** If enabled, commanders inspect the delayed team tactical picture with human cognitive delay (5–15 s) and issue rare posture shifts (`ENGAGE_HOLD`, `SHIFT_EW_SECTOR`, `SET_WCS`, `TOGGLE_RADAR_EMCON`, `RELEASE_RESERVE_WAVE`, `ABORT_MISSION`), taking effect only if comms are intact.

### 6.2 Unit Cost Model & Economic Scoring

Every platform, payload, interceptor, and SHORAD burst declares a YAML unit cost (USD or normalized budget points). Every episode computes:

- DAL Value Destroyed ($\Delta V_{\text{DAL}} \in [0, 1]$)
- Penetration / Leaker Rate ($P_{\text{penetrate}}$)
- True Economic Cost-Exchange Ratio (CER): $(\text{Blue Assets Lost} + \text{Blue Munitions Expended}) / \text{Red Force Cost Committed}$
- CFIT & Friendly Attrition Rate

### 6.3 The 3-Tier Defense Gauntlet

Standardized progression benchmark for human studies and automated AI red-teaming:

| Tier | Blue Capabilities Active | Red Intel & Constraints |
|---|---|---|
| Tier 1: Mountain Screen | Pulse-Doppler radar (clutter + notch + Poisson false plots) + 2-rail boost/sustain interceptors | $\sigma_{\text{intel}} = 150\text{ m}$ on radar/launcher; fixed Red budget |
| Tier 2: Layered Fortress | Adds SHORAD 35 mm airburst covering valley dead zones + directional comms & GNSS jammer | $\sigma_{\text{intel}} = 300\text{ m}$; must survive valley SHORAD & GNSS drift |
| Tier 3: Full Red-Team Boss | Adds Blue Passive RF ESM + short-range EO/IR + distribution of unseen Blue Defense Orders (randomized siting/WCS/salvo) + epistemic sensor & terrain roughness sweeps | Strict cost budget; zero visibility into held-out sitings or seeds |

### 6.4 Automated AI Red-Teaming & Strategy Discovery Harness

Built so an AI strategy agent can autonomously iterate to crack the gauntlet without reward hacking or overfitting:

- **Read-Only Sandbox:** Core physics, Blue fire control, gauntlet YAML definitions, and scoring scripts are read-only. Candidate strategies live exclusively under `src/cuas_sim/policies/red_candidates/` and `scenarios/candidates/`.
- **Pre-Run Contract Gate (< 2 s):** Automatically rejects any candidate violating import-linter truth isolation, schema rules, Red budget cap, or physics invariants before running a sweep.
- **Structural vs. Numeric Split:** The AI agent designs hierarchical tactical structure (force mix, wave sequencing, local evasion FSMs) and declares tunable continuous parameter ranges in YAML (e.g., dive pitch, wave offset, notch trigger range). A local optimizer (CMA-ES or Optuna with Common Random Numbers) tunes those parameters on the 3-variant Dev Blue Suite before reporting results—so the LLM reasons structurally instead of guessing floats.
- **Structured Kill-Chain AAR (`aar.json`):** The evaluator compresses 50 Hz telemetry into a compact causal JSON summary per evaluation (loss breakdown by SHORAD / INTERCEPTOR / CFIT / ENERGY, first-detecting sensor per drone, unmask-to-intercept margin, comms uptime, GNSS drift magnitude, Blue interceptor/SHORAD expenditure). Raw trajectories are never dumped into agent context.
- **Sealed Held-Out Promotion & Provenance Leaderboard:** Top candidates are evaluated on the Held-Out Boss Suite (unseen sitings, WCS doctrines, terrain roughness, and epistemic sweeps) and promoted to `leaderboard.jsonl` with 95% confidence intervals, worst-case Blue-order score, git SHA, and replay pointers for Three.js showcase generation.

## 7. Data Schemas, Provenance & Telemetry Format

### 7.1 Preallocated WorldState (MAX_SLOTS = 64)

Contiguous NumPy arrays indexed `[0 .. 63]` with `active_mask` / `alive` flags:

```python
@dataclass
class WorldState:
    t: float
    step_idx: int
    # Ground Truth Kinematics (ENU meters, radians; NEVER imported by policies)
    pos: np.ndarray                 # (64, 3) float64
    vel: np.ndarray                 # (64, 3) float64
    rpy: np.ndarray                 # (64, 3) float64 [roll, pitch, yaw_ccw_from_east]
    speed: np.ndarray               # (64,) float64
    load_factor_g: np.ndarray       # (64,) float64
    # Ownship Navigation Estimate (drifts under GNSS jamming; readable by ownship only)
    nav_pos: np.ndarray             # (64, 3) float64
    nav_vel: np.ndarray             # (64, 3) float64
    gnss_jammed: np.ndarray         # (64,) bool
    # Status, Resources & Kinematics Phase
    allocated: np.ndarray           # (64,) bool
    alive: np.ndarray               # (64,) bool
    hp: np.ndarray                  # (64,) float32 [0..1]
    energy: np.ndarray              # (64,) float32 [0..1]
    ammo: np.ndarray                # (64,) int32
    cooldown_s: np.ndarray          # (64,) float32
    burn_time_s: np.ndarray         # (64,) float32 (interceptors)
    # Receiver / Link States
    rwr_state: np.ndarray           # (64,) int8  (0=NONE, 1=SEARCH, 2=TRACK_LOCK)
    rwr_bearing_rad: np.ndarray     # (64,) float32
    comms_linked: np.ndarray        # (64,) bool
    emitting_rf: np.ndarray         # (64,) bool  (feeds Blue Passive ESM)
    # Fixed Episode Metadata
    team: np.ndarray                # (64,) int8  (0=BLUE, 1=RED)
    platform_type: np.ndarray       # (64,) int8  (FW, QUAD, INTERCEPTOR, STATIC, UGV_W, UGV_T)
    role: np.ndarray                # (64,) int8
    base_rcs_m2: np.ndarray         # (64,) float32
    micro_doppler_rcs: np.ndarray   # (64,) float32
    bounding_radius_m: np.ndarray   # (64,) float32
    warhead_mass_kg: np.ndarray     # (64,) float32
    unit_cost: np.ndarray           # (64,) float32
```

### 7.2 Telemetry & Provenance Bundle (`runs/<run_id>/`)

Written once at episode completion when `record_telemetry=True` (disabled by default during batch sweeps; enabled selectively for champions/debug runs):

- `meta.json`: Scenario snapshot, unit cost table, terrain metadata + `heightmap.bin` (float32), static viewshed grid for Three.js overlays, entity manifest (.glb asset keys, NATO SIDC codes).
- `frames.parquet` (full 50 Hz): Columnar trajectories (`t, entity_id, x, y, z, qx, qy, qz, qw, vx, vy, vz, alive, hp, energy, rwr_state, comms_linked, gnss_jammed, active_mode`)—full 50 Hz avoids jerky 8 m/frame jumps for 80 m/s diving drones in Three.js.
- `tracks.parquet`: Blue EKF track states (`t, track_id, est_x, est_y, est_z, cov_r, confirmed, is_false_track, assigned_effector`) + passive ESM lines-of-bearing.
- `events.jsonl`: Discrete events (`DETECT, FALSE_PLOT, TRACK_CONFIRMED, ESM_BEARING, RWR_LOCK, JAM_LINK_CUT, GNSS_DRIFT_ACTIVE, COMMAND_NEGATION, INTERCEPTOR_LAUNCH, SEEKER_HANDOFF, SHORAD_BURST, PROX_DETONATE, DIRECT_IMPACT, CFIT, ENTITY_DESTROYED`).
- `aar.json`: Compact Kill-Chain After-Action Report consumed by AI strategy agents.
- `metrics.json` & `provenance.json`: Episode/sweep MOEs, 95% confidence intervals, git SHA, Python/NumPy/SciPy/Pydantic versions, config SHA-256 hash, per-episode outcome table, and Model Validity Envelope.
- Optional `replay.acmi`: Tacview ACMI export.

## 8. Verification, Validation (V&V) & Experimental Rigor

### 8.1 Mandatory Analytic V&V Unit Tests (`tests/vv/`)

All five benchmarks must pass in CI before running trade studies:

1. **Radar Range & Swerling-1 Benchmark:** Verify simulated $P_d(R)$ at fixed SNR and $P_{\text{fa}}$ matches closed-form Swerling-1 within statistical tolerance across $N$ trials, and verify clutter-patch $1/R^3$ scaling.
2. **Zarchan ProNav Autopilot-Lag Benchmark:** Validate AIR_INTERCEPTOR miss distance against a step-maneuvering target against closed-form analytical curves for first-order autopilot lag $\tau$ (Zarchan, *Tactical and Strategic Missile Guidance*).
3. **EKF Consistency (NEES Test):** Verify the Constant-Velocity EKF's Normalized Estimation Error Squared ($\text{NEES} = \mathbf{e}^T P^{-1} \mathbf{e}$) stays within theoretical $\chi^2$ acceptance bounds over Monte Carlo runs.
4. **SHORAD Ballistic Lead & Geometric $P_k$ Benchmark:** Verify a $3g$ lateral turn over $3\text{ s}$ flight time yields $\approx 132\text{ m}$ lead miss (near-zero $P_k$), while zero-maneuver straight flight matches analytic $1 - e^{-\lambda}$ within tolerance.
5. **Endgame CPA & Hopkinson-Cranz Benchmark:** Verify zero tunneling for two 100 m/s head-on entities at 50 Hz, zero detonation outside physical CPA bounds, and monotonic damage scaling with $Z = R / W^{1/3}$.

### 8.2 Structural & Runtime Contract Tests (`tests/contracts/`, < 3 s)

- import-linter enforcing zero WorldState imports in `policies/` and `blue_fire_control.py`.
- Logical Parquet content determinism hash across repeated runs with identical `master_seed`.
- Multi-episode `reset()` isolation verifying zero leaked EKF contact slots, cooldowns, or nav drift.
- Unified `can_engage` gate parity test + zero NaN/Inf check + CFIT loss triggering on forced ground collision.

### 8.3 Aleatory + Epistemic DOE & Statistical Protocol

- **Aleatory Layer:** Paired comparisons across tactics using Common Random Numbers (CRN) via subsystem SeedSequence streams. Report 95% confidence intervals (noting precision bounds: $N=200$ at $p \approx 0.30$ yields $\approx \pm 6$ pp CI; increase $N$ for rare-event estimation).
- **Epistemic Layer:** Wrap studies in Latin Hypercube / Sobol sampling over uncertain model parameters (`clutter_agl_m`, `notch_mps`, `base_rcs_m2`, `c2_latency_mu`, `terrain_roughness_m`, `wind_mps`) and report which tactical rankings remain robust across the epistemic space.
- **Opponent Distribution & Fair Tuning:** Tune each competing Red tactic's continuous parameters fairly via Optuna/CMA-ES, then evaluate against a distribution of Blue Defense Orders (varying siting, WCS, salvo policy), reporting both mean and worst-case performance.

### 8.4 Model Validity Envelope (Auto-Printed on Every Report)

Every CLI sweep report automatically prints its governing simplifications: (1) 3-DOF point-mass + actuator lag (no 6-DOF aero/stall spin), (2) analytical $1/R^3$ clutter + bounded grazing factor (no coherent two-ray rough-surface multipath), (3) analytical EO/IR & passive ESM (no CV/pixel sensing), (4) discrete-time 50 Hz swept CPA, and (5) DEM resolution vs. flight AGL caveat.

## 9. Vanilla Three.js Replay & Video Studio (`viewer/`)

Strictly decoupled offline TypeScript + Vite web app built on vanilla Three.js (`WebGLRenderer`) with a lightweight HTML/CSS HUD (avoiding framework-owned render loops so deterministic external stepping stays trivial).

**Dual-Mode Toggle (V Key):**

- **Engineering / C2 Mode:** Displaced terrain from exact `heightmap.bin` (or three-tile / 3DTilesRendererJS), NATO MIL-STD-2525 / APP-6 billboards (milsymbol), semi-transparent red radar viewshed volumes, dark mountain shadows, EKF uncertainty ellipses, ESM bearing rays, comms links (dashed red when jammed), RWR lock rings, timeline scrubber (0.1x–4x), and event jump markers.
- **Cinematic Mode:** CC0 PBR mountain textures + three-geospatial Rayleigh/Mie atmospheric haze, PBR .glb UAV/interceptor/SHORAD/radar/bunker models (basis-transformed via $B$ and normalized to glTF +Z forward), three.quarks velocity-aligned missile trails, SHORAD tracer/airburst puffs, sub-emitter explosions + point-light flash, smooth chase/overwatch cams, and Split-Screen Mode (C2 left + Cinematic right).

**Deterministic 60 FPS Video Export:** Exposes `window.__advanceFrame(dt)` stepped by headless Chromium (Playwright) piping frames straight into ffmpeg for stutter-free 1080p/4K MP4 reels.

## 10. Repository Layout

```plaintext
cuas-sim/
├── SPEC.md                              # Master living specification
├── AGENTS.md                            # Persistent workspace & coding standards
├── .agents/rules/                       # Flat workspace rule files (with YAML frontmatter)
│   ├── venv-only.md
│   ├── truth-isolation.md
│   └── read-only-gauntlet.md
├── pyproject.toml                       # Python 3.12+, import-linter, pytest, ruff
├── src/cuas_sim/
│   ├── core/
│   │   ├── coords.py                    # ENU conventions, yaw (+East CCW), glTF basis helper
│   │   ├── rng.py                       # SeedSequence.spawn subsystem stream manager
│   │   ├── state.py                     # Preallocated 64-slot WorldState & reset
│   │   ├── engine.py                    # Canonical 8-stage 50 Hz lockstep loop
│   │   └── registries.py                # @register_platform, @register_payload, @register_policy
│   ├── terrain/
│   │   ├── provider.py                  # Parametric (+roughness/seed) & GeoTIFF (rasterio)
│   │   ├── viewshed.py                  # Precomputed min_visible_alt[nx, ny]
│   │   ├── traversability.py            # Precomputed slope_deg & cost[nx, ny] + 2D A*
│   │   └── wind.py                      # Mean wind + seeded OU/Dryden turbulence
│   ├── platforms/
│   │   ├── fixed_wing.py                # 3-DOF energy + actuator lag + terrain-following/CFIT
│   │   ├── quadcopter.py                # Anisotropic 3-DOF + attitude lag + CFIT
│   │   ├── interceptor.py               # Boost/sustain + autopilot lag + G-limit
│   │   ├── static_site.py               # Base sites + vulnerability classes
│   │   └── ugv.py                       # Wheeled/tracked hook (activated M4)
│   ├── systems/
│   │   ├── radar.py                     # Aspect RCS, 1/R^3 clutter, micro-Doppler, Swerling-1, Poisson FA
│   │   ├── passive_sensors.py           # Blue Passive RF ESM + Blue/Red analytical EO/IR
│   │   ├── tracker.py                   # Vectorized CV-EKF + M-of-N + sampled C2 latency
│   │   ├── comms_ew.py                  # N x N Friis graph + directional jammer + GNSS drift
│   │   ├── guidance.py                  # Unified can_engage gate, 3D ProNav, terminal seeker model
│   │   ├── shorad.py                    # Turret slew, servo/dispersion error, ballistic lead
│   │   └── endgame.py                   # Swept CPA: HIT_TO_KILL, PROX_FRAG, AIRBURST, Hopkinson-Cranz
│   ├── command/
│   │   ├── schemas.py                   # Pydantic: BlueDefenseOrder, RedStrikePlan, NegationOrder, Costs
│   │   ├── blue_fire_control.py         # Automated layered fire control under standing orders
│   │   └── observation.py               # Truth-isolated fixed-width padded observation builders
│   ├── policies/
│   │   ├── baselines/                   # Reference doctrinal Red & Blue policies
│   │   └── red_candidates/              # ONLY writable policy directory during AI red-teaming
│   ├── red_team/
│   │   ├── gauntlet.py                  # 3-Tier Dev & Sealed Held-Out Blue Suites
│   │   ├── aar.py                       # Structured Kill-Chain AAR JSON compiler
│   │   ├── tuner.py                     # CMA-ES / Optuna local continuous tuner (CRN)
│   │   └── runner.py                    # Contract gate, promotion logic, leaderboard.jsonl
│   ├── rl/
│   │   └── pettingzoo_env.py            # ParallelEnv wrapper (activated M4)
│   ├── io/
│   │   ├── telemetry.py                 # 50 Hz in-memory buffer -> Parquet/JSON/ACMI
│   │   ├── metrics.py                   # MOEs, CER, CRN paired CIs, optional Stone Soup OSPA/SIAP
│   │   └── diagnostics.py               # Fast 2D Matplotlib elevation/trajectory plots (M0)
│   └── cli.py                           # `sim run`, `sim sweep`, `sim doe`, `sim redteam`, `sim bench`
├── scenarios/
│   ├── gauntlet/                        # Read-only Tier 1, 2, 3 Dev & Held-Out YAMLs
│   └── candidates/                      # Writable candidate YAML plans for AI red-teaming
├── viewer/                              # Vanilla Three.js + TypeScript + Vite Studio
│   ├── src/
│   │   ├── loaders/                     # Parquet/JSON/heightmap loader + ENU->glTF basis transform
│   │   ├── modes/                       # EngineeringMode (milsymbol) & CinematicMode
│   │   ├── vfx/                         # three.quarks trails, SHORAD bursts, explosions
│   │   └── export/                      # window.__advanceFrame(dt) + Playwright/ffmpeg script
│   └── public/assets/                   # Converted .glb models & CC0 PBR textures
└── tests/
    ├── contracts/                       # Fast (< 3 s) determinism, truth-isolation, reset, CFIT
    └── vv/                              # Analytic Radar, Zarchan ProNav, NEES, SHORAD, Hopkinson-Cranz
```

## 11. Curated Open-Source Resources & Assets

| Category | Resource | License & Role |
|---|---|---|
| Milsim Architecture Ref | simldl/bvr-marl ([github.com/simldl/bvr-marl](https://github.com/simldl/bvr-marl)) | MIT — Reference for Protocol interfaces, unified weapon gate, YAML batch runner, milsymbol, ACMI export |
| Heterogeneous Control Ref | lizi-Margin/bvr_sim ([github.com/lizi-Margin/bvr_sim](https://github.com/lizi-Margin/bvr_sim)) | Reference for platform-agnostic tactical commands & fixed-width entity observation tables |
| Defense Tracking Metrics | dstl/Stone-Soup ([github.com/dstl/Stone-Soup](https://github.com/dstl/Stone-Soup)) | MIT — Offline OSPA / SIAP tracking quality evaluation & reference radar models |
| C-UAS Python Ref | theYsnS/drone-defense-simulator | MIT — Clean Python/NumPy C-UAS reference layout |
| Three.js Terrains | xguojf/three-tile / NASA-AMMOS/3DTilesRendererJS | Open-source LOD DEM & 3D Tiles terrain loaders |
| Three.js Atmosphere | takram-design-engineering/three-geospatial | MIT — Physically-based Rayleigh/Mie mountain sky & aerial haze |
| Three.js VFX | Alchemist0823/three.quarks | Open-source batched particle engine (trails, SHORAD bursts, explosions) |
| NATO Symbology | spatialillusions/milsymbol | MIT — Zero-dependency MIL-STD-2525 / STANAG APP-6 icons |
| UAV / UGV 3D Meshes | PX4/PX4-gazebo-models, amvlab/aircraft-models, agilexrobotics/ugv_gazebo_sim | BSD-3 / CC BY 4.0 — Real UAV & UGV meshes (batch-convert to .glb normalized to +Z forward) |
| PBR Textures & HDRIs | Poly Haven (polyhaven.com) | CC0 — 8k mountain rock/dirt/snow PBR textures & 16k sky HDRIs |

## 12. Reordered Execution Roadmap & Milestone Acceptance Gates

Antigravity MUST execute these milestones in order and present verification evidence at each gate before starting the next:

### Milestone 0 — Headless Kernel, V&V Benchmarks & Performance Baseline

Scaffold repo, `.venv`, `pyproject.toml`, import-linter, SeedSequence RNG, 64-slot WorldState, canonical 8-stage loop, parametric terrain (+ roughness + viewshed), AIR_FIXED_WING (+ actuator lag + CFIT), AIR_INTERCEPTOR (+ boost/sustain + autopilot lag + seeker model), radar + EKF + ProNav + swept CPA, and 2D Matplotlib elevation/trajectory plots.

**Gate:** All 5 analytic V&V tests (`tests/vv/`), all fast contract tests (`tests/contracts/`), and `sim bench` throughput report (single-core + 8-core 200-seed sweep) pass.

### Milestone 1 — Full Layered Defense, Multi-Airframe & First Epistemic DOE

Add anisotropic AIR_QUADCOPTER (+ rotor micro-Doppler), SHORAD_TURRET geometric airburst, Blue PASSIVE_ESM + EO_IR, GNSS random-walk drift on nav_state, directional comms jammer, wind/turbulence, Hopkinson-Cranz vulnerability, unit cost table, sampled C2 latency, and BlueDefenseOrder distribution.

**Gate:** First complete Aleatory + Epistemic DOE trade study comparing tuned High-Dive vs. NOE vs. Bait+Split waves across a distribution of Blue orders with 95% CIs, provenance JSON, and printed Model Validity Envelope.

### Milestone 2 — 3-Tier Defense Gauntlet & AI Red-Teaming Harness

Implement Tier 1–3 Dev and Sealed Held-Out Blue suites, `aar.json` compiler, CMA-ES/Optuna local continuous parameter tuner (CRN), pre-run contract gate, and `leaderboard.jsonl`.

**Gate:** Demonstrate an autonomous multi-generation Red strategy run improving Held-Out Boss Gauntlet score across at least 5 generations without modifying read-only kernel files.

### Milestone 3 — Vanilla Three.js Studio & 60 FPS Video Export

Build `viewer/` (vanilla Three.js `WebGLRenderer` + Vite + TypeScript), load 50 Hz Parquet + `heightmap.bin` with verified ENU-to-glTF basis conversion, implement V-key Engineering (milsymbol + viewsheds + tracks) vs. Cinematic (.glb + three.quarks + three-geospatial) + Split-Screen modes, and verify Playwright + ffmpeg 60 FPS MP4 export.

**Gate:** Browser-verified replay of a Generation 1 vs. Champion Gauntlet run exported cleanly to 60 FPS MP4 with zero console errors or inverted rotations.

### Milestone 4 — RL Local Evasion, UGV Multi-Domain & Adaptive Blue

Add PettingZoo `ParallelEnv` wrapper (`parallel_api_test` passing) for PPO local evasion, activate GROUND_WHEELED/GROUND_TRACKED UGVs over `cost[nx, ny]` + 2D A*, and unlock adaptive Blue commander search over BlueDefenseOrder + CommandByNegation.
