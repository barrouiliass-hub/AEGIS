# Milestone 02 AI architecture and scientific contracts

This is centralized strategic reinforcement learning with autonomous operational units.
The learned controller selects high-level commands; vehicle safety/navigation/water
remain explicit operational rules. No individual vehicle neural networks are trained.

## Ownership and training isolation
The original NumPy Environment remains authoritative. Default recording still supports
Milestone 01 replay. `recording=False` removes JSON snapshot/compression from synthetic
data and training loops. Both learned-mode controller calls and Gym action application
invoke `strategic.execute()`, then existing operational ticks and fire_model.step().
Gym uses mode traditional to keep units enabled but replaces its allocator with
NoIntervention. It never calls TraditionalController to repair learned choices.
`none` disables all units; `traditional` uses the unchanged competent baseline.

## Prediction labels and partitions
`prediction/dataset.py:future_labels` copies State and Weather and creates a separate
Generator. It directly calls the authoritative fire model five times with no vehicle
operations. Suppression/fuel from the observed state are retained; weather is fixed.
Eligible: healthy forest with positive fuel and zero suppression at t. Already burning,
burned, suppressed and noncombustible cells are excluded rather than mislabeled negatives.
A positive means eligible cell status becomes BURNING at any t+1..t+5. A healthy cell
with prior burn_history can re-ignite, so labels deliberately inspect future status,
not only a change in the historical bit. Negatives have the same full five-tick horizon
and never ignite. Incomplete horizons raise ValueError and must be dropped. No future
features or live RNG samples are used. Independent labels represent stochastic possible
outcomes, not the actual inevitable continuation of the live mission.

Terrain seeds are permanently partitioned: 1000..1047 training, 3000..3009 calibration,
4000..4011 validation and 5000..5015 final test. Observed ticks 0,4,8,12,20,30,40; even
seeds uncontrolled, odd seeds have prior traditional suppression. Future rollouts still
disable additional suppression. Scenario RNG changes initial ignition locations,
moisture, wind and fuel; terrain/density variation derives from the terrain seed.
Training/validation/calibration/test retain natural eligible-cell prevalence.

## Feature schema (34 float32 columns)
`features.py:extract()` is the only extractor for fit and deployment. Exact ordered
names and schema hash are persisted. r,c is a cell and B the current burning indicator.
All local averages use zero-padded uniform square filters (no map-edge wraparound).

| Columns | Definition/scale | Expected relationship |
| --- | --- | --- |
| fuel, density, moisture | Cell F,D,M, approximately [0,1] | Fuel/density increase, moisture decreases risk |
| elevation | z/8 | Relative position; not a universal monotone hazard |
| slope_x, slope_y | Central gradient/4 | Direction-dependent uphill spread |
| fire_distance | min(Euclidean distance to B,20)/20 | Smaller generally means greater near-term risk |
| wind_x, wind_y | cos θ, sin θ, [-1,1] | Direction combined with spatial fire location |
| wind_speed | v/20 | Stronger directional effect |
| fire_mean_3/7/11 | Σ B / k² for k=3,7,11 | Multi-step nearby-front context |
| intensity_mean_3/7 | Mean current intensity | More active sources increase risk |
| fuel_mean_7 | Local remaining fuel | Intermediate cells enable multi-step spread |
| water_mean_7 | Fraction water cells | Barrier context |
| suppression_mean_7 | Mean protection timer /12 | Existing protection suppresses local spread |
| fire_1_dr_dc (8) | B at eight signed offsets of distance 1 | Immediate directional burning sources |
| fire_3_dr_dc (8) | B at eight signed offsets of distance 3 | Longer-range front orientation |

Feature values contain no time-forward arrays, outcomes or RNG information. Logistic
Regression uses StandardScaler fit on training only. Forests use raw features. Sigmoid
calibration fits separate calibration seeds, then calibration choice/threshold/model
selection use validation only. Final test metrics are computed after choices freeze.
Balanced forest weighting is investigated, and its calibration is measured rather than
assuming weighted outputs are natural probabilities. See PREDICTION_REPORT for evidence.

## Observation contract (143 float32 values, [0,1])
`observation.py` uses row-major 3x3 partitions with integer linspace boundaries.
First 90 values: each sector contributes ten values in this exact order:
burning cell fraction; mean intensity; healthy fraction; burned fraction; mean fuel;
mean moisture; nearest vehicle Manhattan distance to sector center/(2N); number of
vehicles assigned to fires in sector/3; predicted risk mean; predicted risk max.
Standard DQN risk channels are exactly zero; predictive DQN uses the frozen trained
predictor. The same 143→64→64→34 network architecture is used for both policies.

Next eight global values: (cos wind+1)/2, (sin wind+1)/2, speed/20, global burning
fraction, historical damage fraction, mean fuel, max(0,1-t/300), mean moisture.
Last 45 values: 15 per engine — row/(N-1), column/(N-1), water/capacity,
(assigned sector+1)/9 (0=no assignment), destination row/(N-1), destination column/(N-1),
path length/N², nearest station Manhattan distance/(2N), accessible cardinal neighbors/4,
then six one-hot operational states in Enum order Idle/Navigating/Suppressing/Returning/
Refilling/Replanning. No future observations. Sector aggregation is partially observable;
it is not a complete mathematical Markov state despite a fully stateful simulator.

## Action contract and safety
0..26: engine a//9, sector a%9. Stage safely within Manhattan distance two of a reachable
fire in that sector; local priority is distance/intensity, identical in both DQNs.
27..29 request refill for engine a-27. 30..32 hold engine a-30, clearing destination,
path and target until a later strategic assignment; mandatory low-water and evacuation
operations still win. 33 maintains existing assignments. Assignment excludes targets
reserved by other units and searches up to 12 candidates with A*. Empty/unreachable
sectors and returning/refilling/low-water units give a logged invalid no-op. Full-water
refill requests are valid but inefficient. No invalid-action masking is claimed: standard
SB3 DQN evaluates all 34 outputs. Invalid commands receive the documented small penalty.

## Reward and decision timing
Initially four physical ticks per RL decision, or fewer at episode end. Units continue
operating during the interval. One strategic decision controls one engine/sector or
maintains all; there is no greedy assignment fallback. Reward is summed through the
net interval changes, with one interval invalid/reassignment cost:

R = -100 ΔD/F -5 ΔL/F -.0002 ΔW -.0001 T -.02 I -.005 A + 5(1-D_final/F) E.

F: initial forest cell count; ΔD: newly historically affected cells; ΔL: fuel destroyed;
ΔW: water used; T: net endpoint Manhattan travel summed over engines; I: invalid command
indicator; A: replacing an existing distinct assignment; E: episode-end indicator.
Damage/fuel quantities are nonnegative deltas. Fuel is a small secondary cost for later
destruction in already-damaged cells; this intentional overlap is explicitly weighted.
Extinguishment counts do not earn rewards, preventing suppression/reignition farming.
Example: F=1400, 2 new damaged cells, 3 fuel lost, 8 water and 4 travel, valid unchanged
target, nonterminal: -200/1400 -15/1400 -.0016 -.0004 ≈ -.15557.
Terminal reward is preservation, so full forest burnout gives zero bonus. It can still
favor safe inactivity on easy scenarios; empirical policy passivity must be measured.
Endpoint travel undercounts detours inside a decision; exact per-waypoint accounting is
a future metric refinement. Both policies use the identical reward and action rules.

Termination: historical damage >=80% of forest, or no fire after any pending ignition
schedule. Truncation: 300 ticks if not already terminal. Time-indexed weather changes
at tick40 and ignitions at tick80 are shared across evaluation/controllers. A quiet
mission waits for pending ignitions rather than terminating early. Mission success means
fire-free termination below80% damage; it does not imply undamaged forest or human safety.

## DQN, checkpointing and deployment
SB3 vanilla DQN with CPU PyTorch; 64x64 ReLU MLP, learning rate .0005, gamma .98,
batch64, buffer20k, learning_starts256, train every4 decisions for one gradient update,
target update500 decisions, epsilon1→.05 over60% of the run. Two independent fits/instances;
same initial training seed for controlled comparison, not renamed copies. Train scenario
pool10000..10063; validation20000..20003, interval diagnostics20010..20012; final comparison
30000..30011. Default staged budget12k decisions per controller; observed quality, not
budget completion, determines whether a policy can be called effective.

Incremental episode/progress JSONL logs, periodic latest checkpoints and replay buffers;
validation mean reward selects best.zip. Model weights, optimizer, replay buffer and
decision count can resume. RNG states are saved for audit, but in-progress environment
state is not restored: continuation restarts episodes and is not bitwise uninterrupted.
Deployment checks observation/action shapes, mode/schema and predictive artifact digest.
Only trusted local generated joblib/SB3 files may be loaded; pickle formats can execute
code and are not an interchange format for untrusted downloads.

## Graphics and replay
Four modes load actual local artifacts; errors keep the existing mode and explain the
missing/incompatible model. No heuristic substitutes for a missing trained mode.
H toggles learned probabilities; I toggles actual Q/action/reward inspection. Prediction
updates at most once per four simulation ticks when overlay is active, with manual
weather/ignition invalidation. Inference is batched and keyed on state, not per vehicle
or per rendering frame. Predictive policy computes risk at its strategic interval.
Terrain overlay uses one batched mesh, slight height offset and transparency. Historical
snapshots include map/tick/actions/reward/Q metadata and never use a live forecast on
unrelated history. Forecasts assume constant weather/no additional suppression, are
conditional uncertain predictions, and are not observed future events. Q-values are
estimated discounted returns, not action probabilities or fabricated rationales.

## Primary API references
[SB3 DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html),
[Gymnasium environment API](https://gymnasium.farama.org/api/env/),
[sklearn calibration](https://scikit-learn.org/stable/modules/calibration.html),
[PyTorch CPU installation](https://docs.pytorch.org/get-started/locally/).
