# CPU DQN training and preliminary comparison — 2026-12-05

Two independent genuine SB3 vanilla DQNs were fitted, not renamed copies or rules.
Same initial seed71 and train-seed pool10000..10063; standard observations have zero
risk channels, predictive observations contain trained model risks. Both have143 inputs,
64x64 ReLU hidden layers and34 Q outputs. CPU PyTorch2.9.1+cpu (cuda build=None),
two torch threads; learning rate .0005, batch64, gamma .98, buffer20k, starts256,
one gradient step per4 decisions, target update500, epsilon1→.05 over60% of training.

Four physical ticks/decision. Training-step counts exclude validation rollouts; wall
times include checkpointing/validation and occasional concurrent development work.
RSS is process memory, not GPU allocation or a process-isolated peak. CPU utilization
was not continuously sampled; thread budgets and throughput are measured/reported.

| Policy | RL decisions | Training physical ticks | Seconds | Decisions/s | Final RSS MiB | Chosen checkpoint decisions | Validation return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dqn | 12,000 | 47,703 | 277.32 | 43.27 | 344.6 | 10,000 | -30.007 |
| predictive | 12,000 | 47,706 | 351.54 | 34.14 | 391.1 | 10,000 | -35.014 |

Actual model parameter changes, finite values, save/load and strategic action execution
were verified. A separate320-decision genuine smoke fit and40-decision resumed fit
passed automated assertions. Periodic best selection uses four seeds20000..20003;
12 final comparison seeds30000..30011 were reserved before tuning. A12k budget was
chosen as bounded exploratory CPU training, not an adequate-convergence guarantee.
No large search or uncontrolled training loop was used.

Reward, complete observation order, actions, invalid no-ops, termination/truncation and
mathematics are in AI_ARCHITECTURE.md and the expanded learning guide. The local action
executor retains safety/A*/water but does not repair bad learned allocations with the
traditional strategy. Fixed-size whole-map random draws preserve common exogenous
fire samples for equal ticks. Weather at40 and ignitions at80 are shared across modes.

## Preliminary held-out comparison
Each mode uses12 identical scenario seeds/resources/schedules, at most300 ticks.
Preservation is never-ignited forest fraction, not hectares. ± is episode sample SD.

| Controller | Episodes | Preservation % mean ± SD | Water mean | Fire-free success rate | Invalid mean | Net travel mean | Return mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 12 | 67.74 ± 14.79 | 0.0 | 0.833 | 0.00 | 0.00 | -29.853 |
| traditional | 12 | 74.80 ± 13.22 | 626.0 | 1.000 | 0.00 | 403.67 | -22.321 |
| random | 12 | 67.78 ± 14.75 | 38.7 | 0.833 | 27.33 | 119.42 | -30.386 |
| dqn | 12 | 68.98 ± 14.78 | 144.0 | 0.833 | 28.83 | 72.58 | -29.132 |
| predictive | 12 | 69.48 ± 14.92 | 11.3 | 0.833 | 14.33 | 2.92 | -28.256 |

Predictive DQN preserved 69.48%
versus standard DQN 68.98% and traditional
74.80%. Paired predictive-minus-standard
difference: +0.502 percentage points, sample SD 5.616; exploratory t-based
95% interval [-3.066, 4.070] percentage points (12 paired seeds,
t_11≈2.201). This interval includes zero; it does not establish a prediction benefit.
Both learned policies underperform the traditional baseline. Parameter updates and
reloadable models are verified, but convergence and robust effectiveness are not.
The predictive policy is often passive; its lower water use is not evidence of optimality.

“Success” is fire-free termination below80% historical damage; natural fuel exhaustion
can also end fire. Preservation is therefore the primary outcome, not this success
flag alone. Net endpoint travel undercounts within-interval detours. Traditional
reassignment statistics are zero because no strategic RL commands are issued; do not
interpret that as measuring every internal target change. Latency fields distinguish
network-only prediction, observation/predictor preparation and traditional allocation.
Full episode-level quantities, containment times and latency are in experiments/controllers.json.

## Diagnosis and controlled investigations
Early standard validation checkpoints were passive or frequently invalid. At10k the
validation return improved; at12k it worsened, so latest was not selected. Prediction
also failed to produce stable strategic coordination. Likely causes: sparse delayed
damage prevention, many unavailable sector actions, one-vehicle command per interval,
lossy sector summaries, no masking, limited training/scenario budgets and incentive to
avoid some resource/invalid costs. We preserved the competent traditional baseline and
did not add a rule-based fallback disguised as learning.
Measured2/4/8-tick random-policy probes (experiments/interval_probe.json) examine speed,
responsiveness and invalid-action accumulation. Four remains an initial compromise;
random returns are not evidence of learned-controller superiority. Natural versus
weighted/calibrated supervised models were also tested. More training/reward/observation
experiments should use new validation and final-test reserves after inspecting these
final results. Do not tune on these12 test scenarios and call them untouched again.

## Continuation and artifacts
models/{dqn,predictive} contain best.zip/latest.zip, metadata.json,
best_selection.json, validation.json, episodes.jsonl, progress.jsonl, replay.pkl and RNG
audit states. Resume restores optimizer/weights/buffer/decision count, preserves validation
history and rejects incompatible mode/interval/schema. In-progress environment state is
not restored; episodes restart, so exact uninterrupted continuation is not claimed.
Existing fresh runs are protected; choose a new directory or --resume. Standard DQN
does not implement Double/Dueling variants, prioritized replay or arbitrary action masks.
Learning/validation curves are generated only from actual JSONL/JSON logs.

```powershell
.\.venv\Scripts\python.exe lab.py dataset
.\.venv\Scripts\python.exe lab.py prediction-train
.\.venv\Scripts\python.exe tools\prediction_evaluate.py
.\.venv\Scripts\python.exe lab.py rl-train --mode dqn --steps 12000 --seed 71
.\.venv\Scripts\python.exe lab.py rl-train --mode predictive --steps 12000 --seed 71
.\.venv\Scripts\python.exe lab.py rl-train --mode dqn --steps 4000 --resume
.\.venv\Scripts\python.exe lab.py rl-train --mode predictive --steps 4000 --resume
.\.venv\Scripts\python.exe lab.py evaluate --episodes 12
.\.venv\Scripts\python.exe lab.py plots
.\.venv\Scripts\python.exe main.py --mode predictive
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\milestone02_tests.xml
.\.venv\Scripts\python.exe tools\ai_graphics_check.py --mode predictive --frames 900 --onscreen
```
