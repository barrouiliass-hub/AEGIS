# Technical guide

The AEGIS 2.0 implementation is covered in `CORE_CODE_GUIDE.md` and
`HYBRID_INTELLIGENCE_GUIDE.md`. Those documents add the actual 64-feature schema,
common-stream rollout formula, assignment solver, checkpoint checks and CPU limits.

## Milestone 03 final policy and command center

`reinforcement/options.py` collects four-neighbor edges and computes routes on the
current traversal graph. Already-burning cells are blocked as destinations. A blocked
unit origin may have outward edges to permit safe evacuation. Route cost is the
original `1 + .15 |Δelevation|`. One Dijkstra call covers all three starts. Each
assignment entry binds a target and its cheapest reachable stage within Manhattan
distance two. Within a sector, operational ranking uses current intensity or healthy
fuel/density/moisture and route cost. Burning/healthy eligibility, reserved targets,
water, and active refill state determine availability. The ranking and mask have no
prediction dependency. The selected action follows its actual route and dynamic
replanning still checks hazards before movement.

The 384 float32 values in `[0,1]` consist of the 143 historical inputs, 61 action
availability indicators in index order, 54 triples, and 18 extra sector values.
The triples cover suppress actions 0–26 then intercept actions 34–60. Each triple is
`(1/(1+c/8), severity, local_max_risk)`, where `c` is weighted path cost, severity is
current burning intensity or healthy target fuel, and local risk is the maximum in a
clipped 3 × 3 patch. An unavailable triple is zero. The final sector values are
`min(1,Σp/16)` and fraction of cells with `p≥.2` in each ordered sector. Existing
sector mean/max and all added future-risk values are zero in the standard branch.
The local intervention target is identical for both branches given identical state.

`mission.py` wraps four physical ticks per decision with a 300-tick cap. The weather
changes at tick 40 and the same ignition attempts occur at tick 80. During curriculum,
the first 1,024 decisions begin single-fire, nearer, weaker-wind episodes. A started
episode retains its difficulty until reset. All selection and test episodes use the full
protocol. A fire-free end after all scheduled ignitions is low-damage containment at
most 10% historical damage, and fire terminated otherwise. Severe damage at 80% ends
the mission, while timeouts are tracked separately. Effective extinguishment and
preventive wetting are explicit activity counts. Each accepted waypoint adds one unit
to actual travel. Logged net displacement from Milestone 02 is a different measure.

Policy uses one 64×64 actor MLP and one 64×64 critic MLP with Tanh activations. Maskable
PPO collects rollouts of 512, makes five training passes in batches of 128, and uses
learning rate .0005, discount .99, GAE .95, entropy coefficient .025 and clip .2.
`final_policy.py` evaluates the real masked categorical distribution and critic before
applying the greedy feasible action. It records metadata and all scores. The older
DQN inspector still shows Q estimates. Deployment selects on validation preservation
and verifies digests. The app uses deterministic greedy action selection for comparison.

The procedural renderer uses shaded terrain, varied vegetation, shared geometry,
pooled smoke/flame, and current-tick water discharge traces. The dashboard can switch
to a larger classroom viewport. The comparison owns three independent Environment
instances with common starting conditions and broadcast edits. An ignition edit is
attempted in each run, and the physical eligibility of a given cell can diverge by
controller. Replay views only the selected controller's recorded state. A one-mission
save does not export all three runs. Forecasts are cached at decision intervals,
immediately invalidated by weather/ignition edits, and stored with the snapshot.
The display hides cell probabilities below 1% and masks cells that are no longer healthy.

## Milestone 02 current implementation
The original sections below describe the preserved simulation/graphics foundation.
Prediction and RL are now implemented rather than future-only contracts. The full
current feature/observation/action/reward schema and source responsibilities are in
AI_ARCHITECTURE.md. Dataset/model/training/evaluation results are in their dedicated
reports; the new learning-guide chapters connect the mathematics to actual functions.
New source files: prediction/{features,dataset,models,service}; reinforcement/{strategic,
observation,reward,gym_env,training,deployment}; evaluation/{controllers,plots};
visualization/ai_overlay.py and lab.py. Environment adds opt-out recording and learned
controller integration; all original physical transition code remains authoritative.

On Windows, application.py imports CPU PyTorch before Panda3D initializes its OpenGL
context. Actual native testing exposed c10.dll initialization failure with late import.
This adds CPU-runtime startup/memory overhead but allows reliable mode switching without
training on launch. No GPU ML runtime is installed. Forecast updates run at controlled
simulation intervals; inspector formatting and animations do not invoke policy inference.

## Configuration, ownership and execution
`main.py` is the CLI. Headless execution imports only the engine and standard-library
support plus NumPy (psutil is optional measurement support). The graphical branch
lazily imports `visualization/application.py`. This prevents window initialization
inside future training loops. `config.py:Config` is a frozen dataclass with range
checks; invalid modes, nonfinite weather and invalid fire rates raise ValueError.
Scenario .yaml files deliberately use the JSON subset of YAML. Configuration parsing
uses the standard library. `config/training.yaml` records proposals, not enabled modes.

`Environment` owns mutable `State`, weather, the fire RNG, the deterministic controller,
three units, events and a `Recorder`. Its `reset()` creates the same initial map,
ignition, units and RNG streams from the original configuration. Runtime weather
changes are intentionally discarded on reset. `ignite()` rejects invalid cells;
`set_weather()` validates all input before mutation. State modifications are accessible
programmatically for experiments; callers must preserve documented invariants.

## Procedural terrain and spatial conventions
`simulation/terrain.py:generate()` accepts size, NumPy Generator and base moisture,
and returns State, station coordinates and three deployments. Nine Gaussian hills,
a sinusoidal detail field, spatial density and moisture variation create a mountainous
forest. A sinuous river and two intersecting roads divide it. Road crossings of water
are bridges. Roads guarantee reachable stations and starting positions for all seeds.
Roads and water are noncombustible and carry no fuel. Forest is traversable unless
burning; slopes increase travel cost rather than imposing a slope exclusion threshold.
The ROCK terrain enum is reserved and blocks navigation but is not currently generated.

Arrays are indexed `[row,column]`, with columns increasing along +X and rows along +Y.
Z is elevation. Cell centers have integer coordinates. The renderer's triangular
interpolation uses the exact elevation array and diagonal of the ground mesh. Trees,
vehicles, route details and stations sample this same surface. River surfaces follow
the stylized terrain; no hydrodynamic flattening or erosion is modeled.

## State and fire model
`state.py:State` contains float32 elevation/density/moisture/fuel/intensity/suppression,
uint8 terrain/status, and boolean burn_history. Status values are HEALTHY=0,
BURNING=1, BURNED=2, SUPPRESSED=3, NONCOMBUSTIBLE=4. A historical burn means the cell
ever ignited, even if crews save most fuel. BURNED means all combustible fuel was lost.

`fire_model.py:ignition_probabilities()` computes eight independent neighbor hazards
and combines them as `1-product(1-hazard)`. Each hazard uses source intensity, receiver
density, remaining fuel, moisture, wind alignment and relative elevation. Exponentials
are bounded before evaluation; hazards are clipped to [0,.95] and final probabilities
to [0,1]. Slice pairs avoid wraparound. Ineligible cells receive exactly zero probability.

`step()` samples the full probability map using the pre-update state, then decrements
suppression timers, consumes fuel from pre-existing fires, exhausts cells and ignites
sampled healthy cells. New fires cannot propagate a second time in the same tick.
Newly ignited cells start at .4 intensity; explicit ignition uses .65. Existing intensity
rises by .07 per tick to at most 1. Fuel loss is consumption_rate × (.5 + intensity).
Fully exhausted cells become BURNED with zero intensity. `suppress()` removes intensity;
at intensity <= .08 it creates SUPPRESSED status for 12 ticks without erasing remaining
fuel or history. Expired protection returns cells to HEALTHY; ignition is eligible on
the following update. Suppression is applied before fire propagation in each tick.
This operator order is explicit and deterministic, not a physical calibration.

## Operational units and baseline
`agents/firefighter.py:Firefighter` owns identifier, position, speed (cells/tick), water,
capacity, destination, assignment, path, movement credit, operational state and actual
suppression counts. There are three engines with 100-unit tanks. Suppression range is
Manhattan distance <=2. Each action uses at most 8 water units and reduces intensity
by .07 per water unit. At <=10 units, engines seek a reachable station, move there,
switch to REFILLING, add 25 units per tick and return to IDLE at full capacity.

`agents/pathfinding.py:astar()` returns a sequence excluding the start, an empty list
when already there, or None when unreachable. Four cardinal moves cost
`1 + .15*abs(elevation_difference)`. Manhattan distance never overestimates remaining
cost because every move costs at least one. The priority queue discards obsolete
entries. Water, rocks and current fires block traversal. A burning start is allowed
only to support evacuation of a unit whose position ignited between ticks.

Before each waypoint movement, units recheck current accessibility. A blocked next
cell triggers A* again; failure clears the target and enters REPLANNING. If fire
ignites under a unit after the synchronous fire update, the environment requests a
station route, and movement evacuates on the next operational tick. If every exit is
blocked, the unit waits safely; there is no teleportation or modeled vehicle damage.
Vehicle collisions and road traffic capacity are outside the current model.

`baseline.py:TraditionalController.assign()` reserves existing targets, excludes units
refilling/returning, and orders fire targets by Manhattan distance divided by
(.5+intensity). Up to 24 candidates per unit are searched for reachable staging cells
at distance one or two. Reachability is checked using the actual traversal mask;
targets are reserved immediately to avoid duplicate assignments. Existing assignments
are preserved until resolved or unreachable. This is a defensible greedy baseline,
not a globally optimal allocation, and search truncation can miss distant targets.
`NoIntervention` and the mode guard disable all unit operations. Controller Protocol
defines the future integration seam without pretending a learned policy exists.

## Metrics, time and reproducibility
`evaluation/metrics.py:measure()` computes active and completely burned cell counts,
ever-affected area, unignited forest percentage, cumulative water use, extinguished
fires and suppression actions from the actual arrays/units. A saved forest cell can
remain historically affected. Extinguished counts are successful suppression events;
the same cell can ignite later, so they are not unique-cell counts.

`Environment.step()` advances exactly one model tick, assigns/moves/suppresses units,
updates fire, detects containment and records state. Terrain/fire Generators descend
from distinct SeedSequence children. Weather and the controller currently use no RNG.
Graphical jitter has its own seed and never calls the fire Generator. Reproducibility
means identical seed/configuration AND identical timed user commands on the tested
dependency versions. Stochastic outcomes across library versions are not guaranteed.
Paired experiments reuse seeds and scripted weather/ignitions across modes; they must
report many seeds and uncertainty before making performance claims about a policy.

## Recording and replay
`timeline/recorder.py:Recorder` JSON-encodes detached snapshots, compresses with zlib
and stores at most record_limit frames in a deque. Environmental static arrays are
repeated inside each compressed snapshot for simplicity and standalone inspection;
this uses more CPU than binary deltas but stays bounded on the default map. `get()`
deserializes a new object, so historical edits cannot mutate the live state.
`save()` stores schema=1, initial configuration and retained frames in a compressed
local .aegis file. `replay.py:load()` rejects unsupported schemas/empty recordings.
Recordings are trusted local inputs; do not load untrusted arbitrarily large files.
The original RNG state is not serialized: historical inspection is supported, exact
continuation and simulation branching are intentionally not implemented.
Opening saved history uses the CLI's original metadata to build a matching scene.
Returning Live starts a fresh recorder so new ticks cannot append out of chronological
order after loaded historical frames. `tools/replay_check.py` tests this actual CLI path.

## Rendering, camera and UI
`visualization/geometry.py:Mesh` emits procedural triangles with normals and explicit
float RGBA colors. Float colors resolve a packed vertex-color channel swap observed
on this Intel driver. `terrain_renderer.py:Landscape` draws a triangular elevation
surface and road/water overlays. Forest geometry is aggregated in 5x5-cell chunks;
only chunks with changed fire statuses are rebuilt. No thousands of tree NodePaths
are created. Vegetation draws deterministic local variations without simulation RNG.
`vehicle_renderer.py` builds engine bodies, cabins, windscreens, wheels and stations.
There are no external model/texture licenses to manage.

`fire_renderer.py:Effects` preallocates a quality-limited pool of animated flame cones
and optional translucent smoke; it renders only as many cells as pool capacity allows.
All fire still simulates and contributes to metrics when effects are visually capped.
Ambient and directional lights shade static geometry; flames are emissive unlit colors.
Low/medium/high choose 1/2/3 tree attempts per cell and 48/96/160 flame pools. Smoke is
disabled on low. No shadow maps, expensive shaders or external textures are used.

`camera.py:OrbitCamera` clamps orbit pitch, distance and pan bounds. `application.py`
binds mouse/keyboard and samples a ray against the same elevation surface to select
cells. GUI side regions are excluded from map picking. Vehicle display positions
interpolate toward discrete positions each frame; the simulation never reads them.
`dashboard.py:Dashboard` uses DirectGUI controls, functional callbacks and real snapshots.
Replay pauses the live engine; returning Live changes only presentation. A fixed-step
accumulator schedules integer ticks, and capped frame deltas prevent a long UI stall
from triggering an unbounded catch-up. This can slow wall-clock progression under
load but cannot alter outcomes for the same number of ticks and scripted commands.

`graphics_check()` exercises real callback functions, captures the actual framebuffer,
measures startup/RSS/frame durations, and includes one real simulation step each 30
frames. Onscreen checking creates a native window. These scripted checks do not claim
manual mouse usability testing. PNMImage encodes to memory before Python writes PNG
files to avoid the native path-writing problem encountered inside the sandbox.

## Current prediction and reinforcement integration
`PredictionService.predict(environment)` now receives authoritative State/Weather,
extracts the same versioned features as training and returns a detached [N,N] probability
map for five ticks without additional suppression. The horizon/schema are artifact-bound;
they cannot be changed by passing an arbitrary inference argument. Both supervised model
families are genuinely fitted. See PREDICTION_REPORT for the selected model and metrics.

`LearnedController.assign(environment)` conforms to the existing Controller integration
point. It builds the143-channel observation, evaluates a real saved SB3 Q-network and
calls the shared34-action executor. Standard risk channels are0; predictive adds learned
sector risk. Invalid actions remain safe no-ops rather than silently replaced commands.
Hold clears assignment/path until a later policy assignment; safety/refill still wins.
Four ticks/decision, exact reward and episode semantics are in AI_ARCHITECTURE.md.
The expanded reports distinguish implementation, actual training and limited policy quality.
