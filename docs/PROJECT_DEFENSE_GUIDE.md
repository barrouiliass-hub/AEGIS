# Project defense guide

## AEGIS 2.0 questions

- **Does the rollout planner directly know what will happen?** It samples a small
  number of hypothetical futures using detached physical states and shared draws.
- **What does the hybrid actually learn?** Its actor selects one of five feasible fleet
  strategies. It never controls vehicle movement or edits the safety constraints.
- **How did you choose the recommendation?** Validation preservation led selection.
  A registered preservation or resource threshold was required for adopting the hybrid.
- **Why might the probabilities cross between horizons?** Each classifier was fitted
  independently, even though the observed cumulative event labels are monotonic.
- **Why might the learned controller not improve preservation?** The reference is
  already competitive, and the conservative teacher labels heavily favor it. Model
  updates can change probabilities without changing the selected action.

The original Milestone 03 defense material follows for historical context.

## One minute

AEGIS is a local research prototype that tests whether a learned five-tick wildfire
forecast helps an agent allocate three firefighting vehicles. A seeded simulator models
forest conditions and fire spread. A fitted Logistic Regression estimates where currently
eligible cells could ignite without additional suppression. Two comparable Maskable PPO
policies receive the same operational options, and only one receives forecast features.
Both dispatch simulated crews through a shared safety layer. We compared them with a
traditional dispatcher and random controls on reserved terrains. The benchmark quantifies
performance and uncertainty, and the application lets users inspect the decisions that
produced each run. My development used AI assistance. I can explain the algorithms,
trace the implementation, and discuss the evidence and its limits.

## Three minutes

Start with the state arrays for terrain, fuel, moisture, wind and fire. Explain that
each eligible cell draws once per tick against a probability assembled from its burning
neighbors. The full-grid draws from separately seeded randomness are comparable across
controllers. Vehicle movements and suppression execute before the fire transition.

Next explain the counterfactual label. A detached five-tick fire-only rollout supplies
the target, and the features come from the current state. Train, calibration, validation
and test are partitioned by whole terrain seed. The deployed logistic model is the raw
fitted probability model selected by validation AP and batch latency. The overlay is a
forecast under no new suppression and constant weather.

Milestone 02's predictive DQN chose Hold 562 times in 799 diagnostic decisions and
rejected 197 assignments. The final schema gives both policies a route-backed action
mask and an explicit temporary wetting command. The policy still chooses response
type, vehicle and sector. Dijkstra computes feasible staging costs, then the operational
unit moves safely and replans when fire invalidates a path. PPO was selected after an
equal-budget revised DQN comparison. The actor's probabilities and critic's return
estimate can be examined in the app.

Finish with the reserved comparison. Report three independent seeds per policy, 32
paired terrains, the mean difference and its interval from `FINAL_BENCHMARK_REPORT.md`.
Distinguish live examples from the saved experiment. Be ready to explain why a classical
algorithm can win and why this uncalibrated simulator supports conclusions about its own
assumptions. The CPU training and native graphics run locally on integrated graphics.

## Architecture walkthrough

`Environment` owns the authoritative state and RNG. Snapshot renderers display terrain,
risk, particles and actual vehicle positions. `PredictionService` consumes current
state and emits masked probabilities. `ActionOptions` computes legal and useful
reachable objectives from physical state alone. `FinalController` uses the observation,
records the distribution and executes the selected policy action. `Firefighter` handles
A*, response water, interception, hazard checks and refill. `MissionEnv` exposes the
same simulation to a CPU learner. `tools/m03_benchmark.py` freezes validation choices
before running final test terrains, and `tools/m03_results.py` displays the saved evidence.

## Professor questions and answers

| Question | Answer |
| --- | --- |
| 1. What does a Python class do here? | `Environment` groups state and operations such as `step` and `reset`. Each mission has its own instance. |
| 2. Why use NumPy arrays? | Contiguous grids support vectorized neighbor and fuel operations, reducing Python loops. |
| 3. What is a seed? | It initializes deterministic pseudorandom generators so a sequence of random draws can be repeated. |
| 4. Why separate random generators? | Terrain generation and fire spread use separate child streams, so a terrain implementation change does not consume fire draws. |
| 5. What is a cellular automaton? | A grid whose cell states update in discrete time from local state and neighborhood rules. This version is stochastic. |
| 6. Why synchronous fire updates? | All cells use the same initial fire state for a tick, avoiding scan-order propagation. |
| 7. How do wind and slope influence ignition? | The source-to-target direction changes wind alignment. The elevation difference changes the uphill contribution. The final hazard is bounded. |
| 8. Why multiply survival probabilities? | Under the simulator's conditional independence assumption, all neighbors fail to ignite a target with probability given by that product. |
| 9. What happens when water is exhausted? | The unit's state machine seeks a reachable station and refills. Low water blocks elective commands. |
| 10. What happens when a path catches fire? | A waypoint is checked before movement. The unit reroutes or halts, and a unit whose own cell ignites gets evacuation routing. |
| 11. What does A* optimize? | The modeled route cost, combining distance plus an elevation penalty. |
| 12. Why is Manhattan distance admissible? | Moves are cardinal and each costs at least one, so Manhattan distance cannot exceed the remaining route cost. |
| 13. Why use Dijkstra as well as A*? | The mask needs distances from each unit to many staging cells. One sparse graph traversal per source obtains all those distances. |
| 14. Simulating versus predicting fire? | Simulation samples a future branch given current rules. Prediction estimates a probability from features without rolling the live mission forward. |
| 15. What makes the prediction counterfactual? | Training asks how current conditions might evolve with no further intervention, while retaining the effects of earlier suppression. |
| 16. Why exclude currently burning cells? | The target is new ignition in currently eligible cells. Existing fire belongs to the observed state. |
| 17. Why is Logistic Regression machine learning? | Its weights and intercept are estimated from labeled data by minimizing a classification loss. |
| 18. Why keep Logistic Regression over Random Forest? | It led the held-out validation AP comparison and had materially lower measured model-only latency. Both model families were fitted. |
| 19. How is leakage prevented? | Features come from the present, future rolls are detached, and entire terrain groups remain in one prediction partition. |
| 20. Why can ROC-AUC be high with modest precision? | It averages ranking across all thresholds and a large negative pool. Rare positives still produce many false positives near a practical threshold. |
| 21. What does average precision measure? | Precision across recall increments, which helps judge ranking when positives are rare. |
| 22. What does Brier score measure? | The mean squared difference between predicted event probability and binary outcome. |
| 23. Is the deployed forecast sigmoid-calibrated? | The Logistic Regression itself uses a sigmoid link. A separate post-hoc sigmoid calibrator did not improve validation Brier, so it was not deployed. |
| 24. What happens when wind changes? | The authoritative weather changes immediately and invalidates cached display risk. Subsequent model observations use current weather. |
| 25. What is an RL agent here? | A centralized policy maps the observation to a discrete command and learns from simulated returns. |
| 26. Are the vehicles individually trained? | They execute rule-based operational control. One trained policy allocates the fleet. |
| 27. What is the difference between state and observation? | State contains the grid, unit paths and weather. The compact observation aggregates that state and cannot represent every spatial detail. |
| 28. Why did the original predictive DQN remain passive? | Hold dominated the recorded actions, and many desired assignments were unavailable. Coarse observations and delayed feedback are plausible additional factors. |
| 29. What is action masking? | The actor assigns zero probability to options that cannot be executed from the current snapshot and renormalizes the feasible choices. |
| 30. Can the mask make strategic choices for PPO? | The mask permits many combinations and always permits Maintain. The network selects among the feasible alternatives. |
| 31. Is the standard policy secretly given forecasts? | Its risk features are zero. Candidate ranking and mask construction use current physical arrays, routing and unit state only. |
| 32. What is preventive interception? | A vehicle travels to a reachable stage, spends 8 water units in range, and temporarily protects an eligible target cell. If it has ignited by arrival, the unit suppresses fire instead. |
| 33. What do the inspector percentages mean? | Normalized probabilities over available commands under the actual actor. They are unrelated to the probability of fire or mission success. |
| 34. What does the critic value mean? | A state-value estimate of future discounted reward under the learned policy. |
| 35. Why does PPO clip the probability ratio? | Clipping limits how much the surrogate objective benefits from a large policy change on the sampled action. |
| 36. What does GAE do? | It mixes short- and long-horizon temporal-difference residuals to estimate the advantage used by the actor. |
| 37. What is the physical meaning of the reward? | New historical damage dominates. Fuel loss, water, movement and invalid commands have secondary costs. Terminal forest preservation adds utility. |
| 38. How does shaping avoid rewarding activity for its own sake? | It scores changes in a shared threat potential, and its discounted sum telescopes. Moving or consuming water has a cost. |
| 39. What proves real training occurred? | Optimizer updates changed policy weights, independent checkpoints reload, and measured curves and decision logs include actual rollouts. |
| 40. What is a curriculum? | The first segment uses easier single-ignition missions. Later training shifts to the full process. Validation and final tests always run the full process. |
| 41. Can a traditional algorithm outperform RL? | Yes. Good domain rules can exploit structure reliably with small data and limited training. Read the measured comparison for this experiment. |
| 42. How were final scenarios selected? | The 43000–43031 terrain keys were reserved before candidate tuning and run across all controllers with common weather, fire draws and resource limits. |
| 43. Why pair models and terrains? | Conditions strongly affect damage. Paired differences cancel part of common scenario difficulty, and seed rows account for independent training variability. |
| 44. Why aren't simulation ticks statistical samples? | Adjacent ticks share a trajectory and controller state. The evaluated units are terrain scenarios and independent training runs. |
| 45. What counts as containment? | A fire-free mission after scheduled ignitions with at most 10% historical damage. This is a simulator outcome and does not itself attribute causation to crews. |
| 46. Can we use AEGIS in a real wildfire? | It has a coarse synthetic fuel/weather model and no empirical physical or operational validation. Its results concern simulated behavior. |
| 47. How can the demo stay responsive on an integrated GPU? | Batched vegetation meshes, pooled effects, one rendered viewport and inference at simulation decision intervals reduce draw calls and contention. |
| 48. What would you do next? | Gather more independent training seeds, test richer reachability and longer forecast lead time, and calibrate or validate against appropriate real-world data before making operational claims. |
