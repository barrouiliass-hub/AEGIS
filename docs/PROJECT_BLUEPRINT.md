# AEGIS project blueprint

AEGIS 2.0 keeps the historical models and adds versioned long horizons, joint fleet
allocation, detached receding-horizon sampling and one experimental expert-assisted
selector. Strategy metadata is stored with snapshots. The validated recommendation is
loaded from the frozen experiment, while the learning modules remain optional to the
traditional controller. See `AEGIS_SIMPLIFIED_ARCHITECTURE.md` for the full execution flow.

## Final architecture

Milestone 03 extends the strategy layer while preserving the simulation, original
models, prediction dataset and baseline. `ActionOptions` defines a shared 61-action
schema with an executable route, target and stage. The standard and predictive
versions use the same 384 observation channels. Only the predictive version fills the
forecast channels. Temporary wetting is a physical simulation transition with a water
cost. The selected CPU policy is Maskable PPO after candidate validation against DQN.

`MissionEnv` records actual travel and response activity for versioned reproducible
experiments. Train on terrain seeds 41000–41127, select on 42000–42011, then open the
43000–43031 reserve. Historic data are unchanged. `FinalController` verifies the
checkpoint and predictor hashes, shares the operational action builder, and publishes
actual model outputs for snapshots. The app renders a single landscape alongside
comparison metrics from three synchronized simulations. Native and offline benchmark
views read the saved final artifact. The final reports distinguish measured results
from scientific limitations.

## Milestone 02 authorized extension — design before implementation
Preserve all previous modules. Add prediction/features (versioned shared extractor),
dataset (seed-group partitions, independently seeded counterfactual fire-only clones),
models (Logistic Regression, compact Random Forest, held-out sigmoid calibration),
service (batch predictions, strict metadata and tick/state cache). Eligibility is
healthy forest with fuel at t; suppressed/burning/burned/noncombustible cells excluded.
Implementation correction: label positive if an eligible cell becomes BURNING during
five complete future ticks (including re-ignition in cells with prior history); negatives
have a full horizon and never ignite. Weather remains constant. No partial horizons.

Add reinforcement/strategic (34 safe commands), observation (fixed normalized sector,
weather and vehicle vector; prediction channels zero in standard mode), reward (new
damage + fuel loss + small resource costs + preservation terminal reward), gym_env and
training (independent CPU SB3 DQNs, 64x64 networks, checkpoints/logs/resumable buffers).
Strategic decisions every four ticks initially, contrasted with two/eight in probes.
Disable JSON recording during dataset/training; transitions stay inside Environment.
Do not use the traditional assignment controller in learned modes. Vehicle safety,
replanning, suppression and refill remain operational rules.

Training budgets are staged and bounded: initial smoke, then measured decision budget
per controller. Validation selects checkpoints; final evaluation seeds are reserved.
Standard and predictive policies use identical reward/actions/network dimensions.
Whole-map fire draws are already fixed-size each tick, supporting common random
numbers across strategies. Final tests and results must distinguish pipeline success
from empirical learned-policy effectiveness.

Extend graphics with four modes, compatible-artifact gating, a genuine terrain risk
overlay and an inspector showing actual Q-values/actions/rewards/model metadata.
Predict at strategic intervals, not frames. Store maps and decisions in snapshots so
historical views never overlay live forecasts. No fabricated language explanations.
See AI_ARCHITECTURE.md for actual contracts as implementation proceeds.

## Objective and boundaries
The following foundation and initial decisions are the retained Milestone01 record.
Milestone02's authorized extension above is now implemented. Actual data/training/
evaluation status is in the Milestone02 report; empirical policy quality remains weak.
Autonomous Environmental Guard and Intervention System is a local academic wildfire
simulation and resource-allocation prototype. This is a simplified stochastic model,
not validated emergency forecasting. Milestone 01 delivers full simulation, operational
agents, a genuine 3D command center and historical inspection. Trained prediction,
Gymnasium, DQN and scientific comparative conclusions belong to later milestones.

## Architecture and contracts
`config.py` loads validated JSON-compatible YAML scenarios. `simulation/terrain.py`
produces elevation, density, moisture, fuel, terrain classes, routes and stations.
`simulation/state.py` owns mutable arrays and immutable snapshot exports. Coordinates
are (row, column); graphics map column to X, row to Y, elevation to Z.
`fire_model.py` uses synchronous eight-neighbor probabilistic spread and fuel decay.
`environment.py` owns time, weather, units, controller, events, reset and recording.
`agents/pathfinding.py` implements four-neighbor A* with admissible Manhattan distance.
`firefighter.py` implements discrete operational transitions. `baseline.py` allocates
unique reachable targets using travel cost and intensity. No-intervention skips units.
`timeline/recorder.py` stores compressed snapshots in a bounded ring; replay returns
independent arrays and never steps or rewinds the live environment.
`evaluation/metrics.py` computes real metrics. `prediction/interfaces.py` and
`reinforcement/interfaces.py` declare future contracts only.
`visualization/` lazily imports Panda3D, builds procedural geometry and DirectGUI,
consumes snapshots, and interpolates vehicle positions. No rendering random source
or frame time enters simulation transitions.

Data flow: scenario -> seeded terrain -> state -> controller/units -> fire update ->
metrics/snapshot -> recorder and renderer. GUI commands enter environment methods;
displaying historical snapshots never mutates the live state. Fixed simulation steps
are scheduled by a rendering accumulator. CPU learning can import the environment
without importing graphics.

## Initial decisions (2026-12-05, before implementation)
- Panda3D procedural meshes and DirectGUI, avoiding an extra Ursina dependency.
- NumPy float32 environmental fields; uint8 cell/terrain enums, bool burn history.
- Independent SeedSequence terrain and fire streams; controller deterministic ties.
- Pin dependencies after probing installed runtime and package wheel compatibility.
- Static forest geometry batched by spatial chunks; bounded fire/smoke effect pool.
- 40x40 default, three units, safe connected road deployment and water stations.
- Historical snapshots are compressed JSON/array payloads, bounded to 300 entries.
- JSON syntax in .yaml files uses the YAML 1.2 subset without a parser dependency.

## Acceptance matrix
Engine: deterministic initialization, bounded transitions, fuel/suppression/history,
noncombustible invariants, multiple seeds and weather/ignition edits.
Agents: A*, obstacles, unreachable cases, dynamic hazards, water/refill, unique baseline
assignments and complete no-intervention/traditional episodes.
Graphics: actual compatibility probe first, terrain matching elevation, trees, vehicles,
fire/smoke, orbit/pan/zoom, selection, functional controls, weather and replay.
Evidence: pytest, headless rates/memory, graphics screenshots and measured frame rates
where available; exact commands and unresolved limitations recorded.
Docs: architecture, technical and educational explanations, log and final report.

## Constraints and known limits
Windows host, Intel x64 CPU observed. CIM hardware queries are denied by sandbox;
Later psutil inspection reported 15.68 GiB RAM and 12 logical CPUs; the actual graphics
probe identified Intel Iris Xe, OpenGL 4.6. No registered Python via py launcher;
bundled Python 3.12.16 supports the selected wheels in an isolated .venv. Rendering targets
integrated graphics: no external assets, shadows or volumetrics required. Road and
water cells cannot burn. Wind/slope are illustrative influences, not calibrated physics.

## Implemented dependency and acceptance status
Pinned NumPy 2.2.6, Panda3D 1.10.16, pytest 8.4.2 and psutil 7.1.3; full transitive
versions in requirements.lock.txt. Graphical checks use real native Intel rendering,
and inspect screenshots. See VALIDATION_REPORT.md for the exact final checks/results.
No initial decision requiring architectural reconstruction changed during implementation.
Native image output was replaced with in-memory encoding for sandbox compatibility;
mesh colors use explicit float components after visual review exposed channel swapping.
