# Development log

## 2026-12-07 · Milestone 04B audit and experiment design

The workspace, Git refs and existing archives contained Milestones 01–03 only. There
was no Milestone 04A report, forecast family, allocator, rollout planner or evidence.
Recover the Milestone 03 state from `checkpoints/m03_before_m04b.zip`. Build the
missing prerequisites as a separate 04A foundation and measure them before using a
planner as the learned policy's teacher. Preserve all historical results.

Retain the five-tick Logistic Regression and fit independent 15- and 30-tick logistic
models with terrain-disjoint synthetic counterfactual data. Compare traditional dispatch,
coordinated suppression, forecast-aware suppression and short Monte Carlo planning.
Use one expert-assisted fleet strategy selector: behavior cloning of actual rollout
choices, then bounded Maskable PPO starting from the cloned weights. Skip residual
networks and learned values because they add independent research and explanation costs.
Sample budgets and feasible plans are explicit. Only accept the hybrid as recommended
if validation preservation improves by ≥0.5 percentage points, or if degradation is
≤0.5 points with ≥20% savings in water or planning latency against the strongest reference.
Freeze deployment before opening the final reserve. Report any final contradiction.

Forecast terrains: train 46000–46031, validation 46100–46107, test 46200–46211.
Foundation validation 51000–51011. Demonstrations and PPO training 52000–52031,
hybrid validation 52100–52111, untouched final reserve 52200–52223. Common environment
starts, weather/ignition schedules, resources and fire draws. Restrict CPU threads and
store separate versioned outputs. Native graphics will expose actual planner records,
forecast horizons and coordinated fleets without adding a second viewport.

The first foundation trial used fixed orders inside each six-tick decision block.
Traditional's every-tick dispatch remained stronger than its periodically sampled
counterpart. The corrective planner and learned selector now allow the reference
strategy to continue normal dispatch between decisions. Reference rollout branches
use the same behavior. The original fixed-order trial remains separate.

## 2026-12-07 · Milestone 04B results and verification

Fitted independent 15- and 30-tick logistic models, keeping the shipped 5-tick model.
The corrected planner preserved 73.06% on foundation validation. Traditional dispatch
preserved 76.42%, so it anchored the expert. Collected 870 training demonstrations and
311 imitation-validation demonstrations. Two actors completed 1,536 PPO decisions each.
The greedy clone and all inspected PPO checkpoints tied traditional on validation.
The frozen recommendation stayed traditional. On the 24 reserved terrains, the clone,
the hybrid and traditional each preserved 75.76%. The selected hybrid issued 758
traditional strategy choices and zero fallbacks. The rollout planner preserved 75.06%.

Verified the full 77-test suite, the Windows headless launcher and six educational scripts.
Native callbacks, decision traces, screenshots and benchmark evidence are in `output/m04b`
and `experiments/m04b`. Both medium runs are archived (36.4 and 19.5 FPS). Low quality and a
slower benchmark cadence averaged 75.0 FPS, with P99 frame time 113.7 ms. The fixed-order
foundation reproduction matched the archived outcome, water use and duration on terrain 51000.
Details and commands are in `AEGIS_2_VALIDATION_REPORT.md`. `tools/package_aegis_2.py` builds
the separate archive, verifies CRCs and extracted SHA-256 digests, checks benchmark links and
runs the application and the deployed models from the extraction.

## Milestone 03 design and audit

Baseline regression passed 61 tests. A 152-file recovery archive at
`checkpoints/milestone02_before_milestone03.zip` passed ZIP integrity verification.
Inspected the original predictive capture, model traces, forecast results and metrics.
The existing Windows stack reports Python 3.12.16, CPU Torch 2.9.1 and 15.68 GiB RAM.
Installed the version-matched sb3-contrib 2.7.1 alongside SB3 2.7.1.

The previous allocator discovers unavailable commands only after choosing them, and a
healthy sector cannot receive any intervention. Plan: preserve the historic controller,
add a versioned action space with separate interception commands and route-backed masks,
compare improved DQN and Maskable PPO at equal budgets, and apply the selected method
to paired standard and predictive policies. Preventive wetting reuses the simulator's
existing temporary suppression state. Forecast never affects feasibility or shared target
proposals. Judge on validation preservation and retain finals untouched until selection.
Training terrain seeds 41000–41127, validation 42000–42011, reserved final 43000–43031.
Independent model seeds 71, 137 and 211. Preserve the Milestone 02 dataset and predictor.

The interface will keep one rendered landscape and synchronize two headless comparisons.
Use procedural terrain, vegetation and response effects with no asset dependency. A
separate presentation layout and offline benchmark view will consume actual app/experiment
state. Verify native captures, input callbacks, replay compatibility and frame timing.

## Milestone 03 implementation and results

The original checkpoint traces confirmed that the predictive variant spent 562 of 799
decisions on Hold and rejected 197 assignments across the new validation terrains.
Added shared 61-action route-backed options and a 384-value observation. Preventive
wetting spends eight water units and applies the existing timed protection state.
Action execution and the mask use the same computed targets, with shared forecasts
limited to observation inputs in the predictive variant. Cleared stale routes once
suppression ends and recorded each actual movement edge. Changed the fire-free event
text to avoid attributing natural extinction to intervention.

The initial training probes failed to serialize an SB3 NumPy terminal observation.
Filtered that additional field and reran three equal 4,608-decision probes. Improved
DQN's best preservation was 58.53%, plain PPO's 65.03%, and staged PPO's 63.51%. The
staged variant held up better at later checks and kept invalid actions at zero. Used
it for all final variants. Ran six 25,088-decision CPU fits across three paired training
seeds. Final selection on validation preceded 320 reserved episodes. Predictive PPO
and standard PPO produced no invalid commands, and traditional preserved more forest
than either. Both original checkpoints were later run on the same reserves as historical
references. No tuning followed inspection of the reserved comparisons.

Added the new console, one-camera live comparison, presentation view, clearer risk map,
PPO inspector and offline evidence center. A real offscreen startup exposed a Windows
font-path case issue, fixed with canonical resolution and fallback. Initial visual review
also led to vertical camera framing and a full benchmark backdrop. Cached shared geometry
format, preallocated mesh rows and removed temporary arrays from scalar terrain sampling.
Final native low/medium/high checks averaged about 83/50/42 FPS. Medium p99 remained
about 194 ms during tick-heavy updates. Recorded stability samples and all captures.

Executed 70 tests, native window checks, old replay compatibility, headless launcher,
dependency and compile checks. Generated seven evidence plots, the benchmark report
and the project defense materials. Packaging excludes regenerable large artifacts
while preserving the evidence and saved models in the working directory.

## Milestone 02 — initial audit and proposed decisions (2026-12-05)
Baseline rerun: 45 passed in 17.13s; Python 3.12.16, 15.68 GiB RAM, 12 logical CPUs.
No sklearn/Gymnasium/SB3/PyTorch installed. Full source/docs checkpoint created at
checkpoints/milestone01_before_milestone02.zip (52 files); user work preserved.
New user assignment supersedes the previous Milestone-01-only scope in AGENTS.md.
Plan: CPU PyTorch, sklearn 1.7.2, Gymnasium 1.2.2, SB3 2.7.1 (wheel resolver checked).
Risks: original full compressed snapshots dominate training cost; disable recording
in training while preserving default replay. Existing mode guards must be extended
without letting the traditional allocator overwrite policy decisions. Counterfactual
labels require copied arrays and a separate RNG. Calibration must use distinct scenarios.
Validation and final test seeds are separated before fitting. No convergence assumed.

## Milestone 02 — implementation, experiments and corrections
Implemented shared34-feature extraction and schema; deterministic86-group synthetic
pipeline (841,569 rows); detached five-step no-additional-suppression rollouts preserving
current fuel/protection and constant weather. Corrected the proposed burn-history-delta
label design: historically affected healthy cells may re-ignite, so labels inspect
future burning status directly. Full horizons only; zero invalid/missing feature values.
Natural class prevalence retained. LR and two compact forest variants genuinely fitted;
distinct calibration/validation/test seeds. Evidence selected Logistic Regression by
validation AP and latency. Forest weighting/calibration tradeoffs were measured, not assumed.

Implemented 143-channel Gym wrapper,34 safe commands, explicit damage-preservation reward,
four-tick decisions,300-tick limit and common weather/ignition schedules. Both Gymnasium
and SB3 checkers passed. Training disables replay compression while preserving default
application recording. No greedy allocation fallback exists in learned modes.
Independent standard and predictive CPU DQNs each trained12k decisions (~47.7k physical
ticks). Validation chose10k checkpoints for both. Real finite parameters changed; model/
buffer/checkpoint loading and320+40-decision smoke/resume tested. Standard training took
277.32s, predictive351.54s in measured runs with other development work occasionally active.
No convergence claimed; logs show unstable validation and substantial invalid/passive actions.

Integrated four artifact-gated native modes, batched terrain prediction overlay, actual
Q/action/reward inspector and recorded historical predictions. Native execution initially
failed c10.dll initialization after OpenGL context creation; preloading CPU torch before
Panda fixed Windows DLL order. This increases startup/RSS, recorded transparently. Cached
unchanged GUI text after measuring layout overhead. Aligned pre-transition clock between
Gym and deployment, added predictor digest compatibility and manual-weather/ignition
forecast invalidation. Nested AI snapshots now deep-copy lists/dicts. All modes/reset/
historical isolation are exercised through actual native app checks.

Final60-test suite passed in26.70s; all45 original tests retained. compileall/pip check
passed. Headless predictive CLI40ticks with recording succeeded without graphics imports.
60 reserved evaluation episodes completed (12 per five strategies). Predictive69.48%
preservation, standard68.98%, traditional74.80%; paired predictive-minus-standard difference
0.50 percentage points with exploratory95% interval[-3.07,4.07], no established benefit.
Likely limitations diagnosed: sparse/delayed consequences, many invalid actions, lossy
sectors, limited training budgets and passive local optima. No baseline weakening or
post-test tuning was used. More controlled training/validation and new held-out reserves
are recommended for Milestone03. Final reports/plots derive from saved artifacts only.

## Milestone 02 — final closeout checks
Added explicit missing/incompatible policy-artifact gate regression; final full rerun:
61 passed in37.31s. Native900-frame checks with overlay/inspector and periodic physical
steps: traditional42.61FPS, standard41.47FPS, predictive43.98FPS; each verified all four
mode switches/reset and detached historical inspection. Screenshots/real prediction-error
plots visually reviewed. Model artifacts are distinct; source recovery ZIP passed integrity
check. Five dedicated reports and a36-artifact SHA256 manifest were assembled from actual
outputs. No graphical application was left running. Remaining policy-quality, synthetic
validity, short-duration graphics and continuation limitations are documented explicitly.

## 2026-12-05 — inspection and design
Empty git workspace confirmed. `py -0p` reports no registered Python; bundled Codex
runtime located. Windows 10.0.26300 and Intel family 6 model 186 reported; CIM denied.
Plan: probe runtime, create isolated environment, verify Panda3D graphics early, then
implement engine/agents, renderer, integration tests and educational documentation.
Decision: use Panda3D directly for batching and full control, rather than Ursina.
Acceptance and module contracts recorded in PROJECT_BLUEPRINT.md before code.
No subsystem or performance result is claimed yet.

## Engine, agents and history implementation
Implemented config validation; NumPy terrain/state/weather/fire modules; Environment;
A*, operational engines, unique-target greedy baseline, metrics, bounded compressed
snapshots, replay loading, and future predictor/policy Protocols. Rejected fake AI modes.
Files are under aegis/{simulation,agents,timeline,evaluation,prediction,reinforcement}.
Decision: stage crews within Manhattan distance two rather than route into fire.
Decision: suppression preserves fuel and historical damage. Frame clocks never enter
engine transitions. Static arrays repeat inside compressed snapshots, favoring clarity
over delta complexity. Limitations: no physical calibration, traffic or exact checkpoint
continuation; candidate search is capped to bound baseline allocation cost.

## Runtime and graphics integration
Bundled Python 3.12.16 supported pinned NumPy/Panda3D wheels; 3.11 was unavailable.
Created project .venv. Initial downloads failed with connection resets in the sandbox;
an approved dependency-install retry succeeded. No global packages were modified.
Graphics probe created an Intel Iris Xe OpenGL 4.6 context at 1280x720. The first probe
referenced an unavailable sample cube, replaced with generated geometry. Native PNG
file output failed inside the sandbox; in-memory encoding plus pathlib writing worked.
Created procedural mesh builder, forest chunks, terrain overlays, vehicles/stations,
pooled animated flames/smoke, orbit camera, DirectGUI dashboard and integrated CLI.
Panda font loading required a normalized path string rather than Filename argument.
Offscreen output has no mouse watcher; input handlers now tolerate its absence.
An uninitialized damage flag in empty tree cells was fixed after integrated execution.

## Tests, visual review and corrections
Initial pytest: 44 passed, one replay mismatch (JSON converts tuples to lists). Fixed
snapshot contract to return consistently JSON-native coordinate lists; rerun 45 passed.
First captured application screenshot revealed swapped mesh red/blue channels; explicit
float vertex colors fixed the Intel packed-color problem. Added normals, ambient/sun
lighting, widened the initial camera and joined road/river edges. Visual review then
confirmed orange fire, red vehicles and blue water. Reduced redundant weather events.
GUI initialization initially risked replacing spatial moisture with a uniform slider
value; initialized it from actual mean moisture and added an assertion that GUI warmup
does not mutate engine state. Reset now synchronizes controls to the reset environment.

## Verification and documentation
Implemented tools/benchmark.py (2,000 ticks per mode with repeated weather/ignitions)
and graphical checks exercising real DirectGUI callbacks, replay isolation and snapshots.
Ran offscreen and native-window checks; full measured results are in VALIDATION_REPORT.
Native windows can emit SetForegroundWindow failed when OS focus is held elsewhere;
they still render, run callbacks and capture correctly. Manual human mouse usability
and hours-long soak testing remain unverified. Completed technical and progressive
learning guides and reproducible launch commands. No comparative AI results claimed.

## Final replay and regression review
Final full suite: 45 passed in 14.03 seconds; compileall completed. Zero-step CLI now
returns initial metrics. The saved-file CLI path was exercised in a bounded native
window by tools/replay_check.py. It exposed a chronology issue when returning to a fresh
live scenario: old frames could precede new step-1 frames. Live now starts a new recorder
when leaving a loaded recording. Native replay assertions passed (200 -> 199 historical,
live remains 0, Live -> clean 0/1 recording); headless CLI regression rerun passed.
Final medium native graphics check: 1,800 frames, 66.24 FPS, p95 22.91 ms; 60 timed
simulation updates. Final screenshot visually inspected after color/road-edge fixes.
All seven required documentation files exist; output evidence and screenshots remain
in the workspace, and reports retain the measured summaries.
