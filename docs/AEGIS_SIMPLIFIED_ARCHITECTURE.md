# AEGIS at three levels

## Beginner

The grid is the forest. Each tick, wind, moisture, fuel and nearby fire affect which cells ignite.
Fire engines travel to a reachable location, put out burning cells or wet threatened vegetation.
The map shows the simulation. The colored overlay shows estimated chance of ignition. The Strategy Explorer
shows alternative engine plans and what the planner observed in its sample futures. The benchmark lets you
see whether the experiments support an improvement over the traditional controller.

## Engineering student

`Environment.step` sequences decision, vehicle actions and fire transitions. Separate terrain and fire RNG
streams support paired comparisons. The predictor reuses vectorized features for all trained Logistic
Regressions and estimates risk conditional on fixed weather and no new suppression. A coordinated planner
solves a maximum-weight vehicle–target matching and optionally scores detached eight-tick futures. The
hybrid policy chooses one complete candidate at six-tick intervals. Its actor probabilities come from training
on expert examples plus on-policy exploration. The same operational engine validates and executes all strategies.

## Technical defense

The fitted predictor's log-odds are `z=b+wᵀx` in standardized feature space. The local fire probability is
`1−∏(1−q)` over contributing neighbors. The matching objective is additive over selected vehicle–target
pairs and exclusive per target. Counterfactual score `mean(d+.012w+.35q)` is calculated with two common
sample seeds to reduce noise from unrelated draws. Short horizons can overlook future coordination costs.
The teacher defaults to the validated reference unless both paired draws support an alternative and the mean
gain passes the documented threshold. Behavior cloning uses cross entropy on expert labels. Maskable PPO
fine-tunes the same actor with a clipped likelihood surrogate. Forecast models and policy artifacts are
versioned and digest-checked. The held-out comparison uses untouched terrain seeds and reports uncertainty.

## From launch to an autonomous action

1. Run `RUN_AEGIS_2.bat` for the validated recommendation. To study the planner directly, run
   `python main.py --mode planner_v4 --preset multiple` from the project environment.
2. The application constructs the terrain and initially pauses. Press H to show risk and J to choose the
   trained horizon. Step once to compute the first plan and move the selected engine.
3. Press E to open the recorded strategy decision. The selected row shows a measured rollout estimate
   in planner mode or an actual probability in learned mode. Click another row to compare fleet orders.
4. Close E and press L for paths. Step the simulation and check the engine's actual position, water reserve
   and status. At the next strategic decision the explorer includes the preceding observed interval.
5. Press C for synchronized controller views or B for the saved formal benchmark. Simulation details and
   scientific outcomes are in the reports and the three-case decision walkthrough.
