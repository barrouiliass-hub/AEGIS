# Expert-assisted fleet intelligence

## What is learned

The five-, fifteen-, and thirty-tick Logistic Regressions learn ignition probabilities from synthetic labels.
The operational rules and Hungarian allocation construct candidate orders. The rollout planner evaluates
their outcomes with the fire simulator. The Maskable PPO actor learns which fleet strategy to select.
Its network never supplies a vehicle waypoint or controls the safety checks. When it selects Traditional
dispatch, the traditional allocator continues between decisions. That selection is an actor output. A
fallback happens only on a rejected order, unusable distribution, or exhausted rollout budget and is logged.

## Multi-horizon estimation

For an eligible cell, Logistic Regression calculates `p_h=1/(1+exp(-z_h))`, where
`z_h=b_h+Σ_j w_hj(x_j−μ_j)/σ_j`. Here `h` is the horizon, `x_j` an input feature,
`μ_j` and `σ_j` training means and scales, `w_hj` fitted weights and `b_h` the intercept.
For `z_h=.7`, `p_h≈.668`. The label is whether the cell ignited by `h` in an independent fire-only branch.
Estimating a different horizon changes the label and coefficients. Models share features and train/test
boundaries. Their outputs can cross because the fits are independent. This is a synthetic simulator forecast
under fixed weather and without additional suppression, not a real-world hazard assessment.

`fleet.forecast_at_arrival` takes the first trained horizon at or beyond the estimated route length in ticks.
An eight-tick arrival uses the fifteen-tick model. If an arrival exceeds thirty ticks, we use the last trained
horizon and do not extrapolate. Interception reads the target cell's probability. Suppression reads the maximum
among nearby cells because its active target is already burning and has no new-ignition forecast.

## Operations and assignment

`ActionOptions` uses the existing sparse grid navigation. `fleet.coordinated` creates a score matrix for
available vehicles and distinct candidate target cells, with zero-value dummy assignments. If `b` is the
current urgency/forecast benefit and `c` the weighted route cost, a matrix entry is `b/(1+.24c)`.
For `b=2` and `c=4` this is `1.0204`. The Hungarian solver maximizes the sum with at most one vehicle per
target. Already assigned or refilling units keep their orders. Safety checks use traversable paths, water and
the current state. The 61-action historical DQN/PPO options keep their previous semantics.

## Model-based planning

At each sixth tick the selected planner builds up to five distinct candidate plans. It copies the fire arrays,
weather and vehicles, and gives every candidate the same two independent random streams within that decision.
It advances each detached branch for eight ticks. The future branch holds weather fixed and does not know future
manual or scheduled ignitions. With `d_s` new damaged cells, `w_s` water units and `q_s` the sum of one-tick
ignition hazards at branch end, minimize `mean_s(d_s+.012 w_s+.35 q_s)`. For `d=4`, `w=8`, `q=.4`, the
score is `4+.096+.14=4.236`. Samples and their standard deviation are recorded. Two draws cannot support a
precise probability estimate. This is receding-horizon control: apply a selected strategy over six ticks, then
refresh from the observed state. Eight simulated ticks are a planning horizon, not the operating interval.
The deterministic ceiling of 80 simulated transitions is checked before evaluating each candidate.

## Expert-assisted learning

The expert is **traditional dispatch plus a conservative rollout override**. The reference won the corrected
foundation benchmark. In a demonstration, a simulated alternative can replace it only if the average objective
gain is at least .5 units and neither paired sample gets worse. The teacher is a heuristic, trained models are
separate, and the original reference remains a fair evaluation arm. Demonstrations record separate terrain groups,
available actions, objectives, sampled outcomes, weather, water, vehicles, executed decision and real reward.

The behavior clone minimizes `L=-mean(log π(a_expert|o,M))`: `o` is the observation, `M` the feasible mask,
and `π` the softmax over feasible actions. An expert action at probability .75 contributes `.2877` loss.
An invalid candidate gets exactly zero probability. The 64 input values are 7 environmental features, 9 risk
summaries, 18 fleet features and 30 candidate-plan summaries. The learner never sees the sampled future scores.
An actual Maskable PPO run initializes from the cloned actor and improves the same shared mission reward by
interacting with independent simulator environments. Its clipped likelihood ratio uses the feasible action
distribution during training and inference. The critic fits return, and no learned terminal value is used inside
the rollout planner. The app displays action probabilities and recorded execution, not a narrative of reasoning.

For the PPO surrogate, `r = πnew(a|o,M)/πold(a|o,M)` compares the updated actor to the actor that sampled the
action. The minibatch uses `min(r A, clip(r,1−ε,1+ε) A)`, where `A` estimates the action's advantage over
the critic baseline and `ε` is the clip width. If probabilities go from .50 to .65, `r=1.30`. With `A=.40`
and `ε=.20`, the two terms are `.52` and `.48`; the sample contributes `.48` before averaging. SB3 also
trains the critic and includes the configured entropy term. The observed parameter updates did not change the
greedy strategies on the reserve.

## Complexity audit and ablation

Practical launch uses the validated recommendation. The separate learned selector tests whether imitation and
fine-tuning improve on that reference. The periodic traditional control isolates decision cadence. Coordinated
suppression versus risk-prioritized suppression changes forecast-based ranking while preserving the allocation
mechanism. Mixed fleet adds interception. The planner adds explicit future sampling, and the clone and PPO test
amortized decisions with and without on-policy updates. These comparisons do not isolate every scoring weight.
Separate reference, planner, clone and hybrid rows are necessary to attribute improvements correctly.
Residual networks and learned terminal values were left out to keep the code and defense tractable. See the
04B report for why the stronger operational recommendation may be the older controller.

| Component | Complexity and measured contribution |
| --- | --- |
| Traditional dispatcher | Smallest operational dependency. Equal to the best learned result and faster to dispatch. Default for the classroom launcher. |
| Logistic forecasts | One explainable score per horizon and shared features. The held-out forecast results support risk visualization. Adding forecast ranking did not improve the paired suppression comparator. |
| Joint allocation | One table and one solver enforce exclusive targets. The solver is useful for teaching coordinated assignments. Closed-loop preservation remained below traditional here. |
| Explicit rollouts | Traceable objective and detached samples support technical defense. Two draws limit certainty, and synchronous evaluation can pause the GUI. Equivalent immediate orders are deduplicated, even though continuation could differentiate them later. |
| Clone and PPO | One compact actor, one strategy space and shared route safety. Two seeds gave a reproducible negative learning result. Keep the experimental checkpoints available without requiring them for recommended dispatch. |
