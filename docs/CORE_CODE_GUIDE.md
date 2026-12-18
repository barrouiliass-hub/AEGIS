# Core Python code for the project defense

Read the first six rows closely. The GUI, packaging and benchmark presentation can be studied later.

| Source | Inputs and outputs | Line-by-line reading path |
| --- | --- | --- |
| `aegis/simulation/environment.py` | `Config → Environment`; `step() → telemetry`; `snapshot() → detached dictionary` | Seed independent generators in reset. Increment tick. Invoke the strategic controller. Run each vehicle's operational state machine. Apply synchronous fire update. Evacuate threatened units. Save a detached snapshot if recording. |
| `aegis/simulation/fire_model.py` | NumPy state and weather → cell hazards and synchronous transitions | Loop through eight offsets. Crop the slices at edges. Multiply survival from all neighbors. Convert to ignition probability. Compare against one grid of random draws. Update fuel and status against the previous burning mask. |
| `aegis/agents/firefighter.py` and `pathfinding.py` | Vehicle position, water and objective → actual route, movement and discharge | Check refill/exit first. Validate current assignment. In range, suppress or wet an eligible cell. Otherwise check the next waypoint, replan if blocked, move and count the accepted edge. A* uses a heap and an admissible Manhattan lower bound. |
| `aegis/prediction/features.py`, `horizons.py` and `tools/m04_forecasts.py` | State arrays, weather, `h` → feature matrix and probability map | Construct present-state predictors. During fitting, roll a copied fire state and observe future labels. During inference, verify horizon/schema, then run the fitted model on the shared features. Reshape and mask ineligible cells. |
| `aegis/agents/fleet.py` | Current snapshot and three forecast maps → candidate `FleetPlan` orders, rollout summaries | Duplicate current orders into a new plan. Calculate each available vehicle/target score. Hungarian assignment gives unique targets. Mark duplicate plans. Copy the full physical state for each rollout and use shared random sample seeds. Score damage, water and remaining threat, then select minimum. |
| `aegis/agents/fleet_controller.py`, `aegis/reinforcement/hybrid.py` and `tools/m04_learn.py` | Feasible plans and current observations → policy output and accepted strategy | Encode 64 values and mask the candidate list. Collect a teacher action on separate scenarios. Fit masked cross entropy on demonstrations. Initialize PPO from the clone and update from simulated rewards. At inference, verify digests, apply the highest feasible probability, and record probabilities, executed orders and fallback. |
| `aegis/visualization/application.py`, `strategy_explorer.py` | Detached snapshots → live map and replay UI | Use recorded forecast horizon/status. Render one viewport. Draw the latest recorded candidate data and actual unit state independently. |
| `tools/m04_benchmark.py`, `tools/m04_graphics.py` | Frozen policy, reserve keys and native session → actual evaluation/capture files | Run paired terrain episodes, retain environment traces, compute paired confidence intervals, and verify the actual Panda3D callbacks. |

A useful code block to explain from `fleet.score_plans` is the sequence `branch = detached(env)`, then
`branch.rng = ...`, `apply_plan(branch, plan)`, `branch.step()` inside the horizon loop, and append the
objective. `detached` duplicates all changing physical state. The new seed keeps counterfactual draws out
of the main simulation and preserves pairing across candidates. `apply_plan` respects the same execution code
as deployment. The last line scores hypothetical consequences. `FleetController.assign` later chooses one
plan and only then mutates the live mission. The plan routes are lists of `(row,column)` grid coordinates.

## Imports and data used in the defense

- **Simulator.** `Environment` owns `state`, `weather`, `units`, `rng` and the scenario clock. NumPy arrays
  in the state have shape `(size,size)` and use integer cell states or floating-point fuel and intensity.
  `fire_model.ignition_probabilities(state, weather, spread_rate)` returns one probability per cell.
  `fire_model.step(state, weather, config, rng)` advances the arrays in place using the old burning mask.
  `Environment.snapshot` supplies copied and JSON-compatible information to history and the renderer.
- **Vehicles and routes.** `Firefighter` uses `Operational` values to track states such as returning,
  refilling and navigating. Its route is an ordered waypoint list. `astar` keeps tentative costs and paths
  in dictionaries and visits the most promising cell with `heapq`. The weighted coordinated routes use the
  shared sparse `ActionOptions` reachability data, which returns a path for each specific unit and objective.
- **Forecasts.** `ForecastFamily.predict(env, horizon)` uses NumPy reshaping and a fitted scikit-learn pipeline
  read with Joblib after the digest check. `features.extract` writes one feature vector per grid cell.
  `model.predict_proba(x)[:,1]` reads the learned probability of the positive label. `ForecastFamily.all`
  returns a mapping from trained horizons to masked grids and shares cached features for the current state.
- **Plans.** `Order` stores target, stage, route, status, intervention role, ETA and optional risk. `FleetPlan`
  pairs a strategy index with the tuple of engine orders. `linear_sum_assignment(scores, maximize=True)`
  returns matched row and column indices. Translate back to vehicle and target only for positive assignments.
  `score_plans` returns selected index, per-candidate measurements, fallback reason and simulated ticks used.
- **Learned strategy.** `StrategyEnv` exports Gymnasium reset, step and `action_masks` conventions.
  `strategy_observation` builds a 64-element NumPy `float32` vector from current environment, forecast,
  fleet and candidates. `policy_output` passes it to the Torch-backed Maskable PPO actor, checks feasible
  probabilities and returns five categorical scores. `FleetController.assign` records and executes a safe
  candidate, and `fit_clone` applies the negative-log-likelihood gradient with Torch Adam.
- **Presentation and experiments.** `Application` imports Panda3D and renders detached snapshots.
  `StrategyExplorer` reads the recorded `candidates` and `previous_interval`. The CLI keeps this dependency
  outside the headless route. `tools/m04_benchmark.py` owns terrain partitions and matched comparisons.

A Python example for each main concept is in `learning_examples`. They use short tables and printed
intermediate calculations. Try modifying one input and predicting the output aloud before running it.
