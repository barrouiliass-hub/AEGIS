# AEGIS Milestone 02 report — 2026-12-05

## Executive status
Integrated implementation, actual supervised/DQN training and available verification are
complete. Empirical learned-policy quality remains limited: robust prediction-aware
allocation superiority is **not demonstrated**. Both learned controllers are genuine,
saved/reloadable and functional, but they underperform the traditional baseline in this
preliminary comparison. This is a research prototype, not real-world wildfire forecasting.

Predictive DQN preserved 69.48%
versus standard DQN 68.98% and traditional
74.80%. Paired predictive-minus-standard
difference: +0.502 percentage points, sample SD 5.616; exploratory t-based
95% interval [-3.066, 4.070] percentage points (12 paired seeds,
t_11≈2.201). This interval includes zero; it does not establish a prediction benefit.
Both learned policies underperform the traditional baseline. Parameter updates and
reloadable models are verified, but convergence and robust effectiveness are not.
The predictive policy is often passive; its lower water use is not evidence of optimality.

## Architecture and delivery
Preserved Milestone01 NumPy/Panda3D simulation, operational engines, traditional baseline,
camera, scenarios/weather/ignitions, quality controls and detached replay. Added shared
34-feature extractor/schema; seed-group synthetic dataset and counterfactual labels;
genuine supervised models with held-out calibration; batch inference/cache;143-value
Gym observation,34 safe strategic actions, reward/termination; two independent CPU SB3
DQN fits with checkpoints/logs/resume; held-out controller evaluation and real plots.
Graphics adds four artifact-gated modes, batched terrain heatmap/legend/timestamp,
actual Q/action/reward/checkpoint inspector and historical forecasts/actions.

New modules: aegis/prediction/{features,dataset,models,service};
aegis/reinforcement/{strategic,observation,reward,gym_env,training,deployment};
aegis/evaluation/{controllers,plots}; visualization/ai_overlay.py; lab.py and evidence tools.
AGENTS/README/blueprint/technical/learning/development/validation documentation updated.
Dedicated dataset/prediction/training/architecture reports record schemas and limitations.
The learning guide adds30 substantial ML/RL chapters with equations/examples/defense Q&A.

## Dataset and supervised evidence
841,569 eligible-cell observations,86 terrain groups; schema aegis-features-v1-6c7349bc6ccf.
Five complete future ticks, no additional suppression, constant weather, independent
cloned rollouts; current suppression/fuel preserved. Current burning/burned/protected/
noncombustible cells excluded; incomplete horizons rejected. No scenario leakage.

| Partition | Scenarios | Terrain seeds | Rows | Positive | Negative | Prevalence |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| train | 48 | 1000–1047 | 469,092 | 3,547 | 465,545 | 0.00756 |
| calibration | 10 | 3000–3009 | 98,192 | 606 | 97,586 | 0.00617 |
| validation | 12 | 4000–4011 | 117,406 | 832 | 116,574 | 0.00709 |
| test | 16 | 5000–5015 | 156,879 | 921 | 155,958 | 0.00587 |

| Model | Val AP | Test AP | Precision | Recall | F1 | ROC-AUC | Brier | Batch ms | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic | 0.4699 | 0.4695 | 0.4063 | 0.5722 | 0.4752 | 0.9936 | 0.004005 | 1.771 | 2,360 |
| forest | 0.4580 | 0.4661 | 0.3863 | 0.5700 | 0.4605 | 0.9928 | 0.004022 | 31.982 | 1,382,989 |
| forest_balanced | 0.4407 | 0.4400 | 0.3483 | 0.5993 | 0.4405 | 0.9923 | 0.004310 | 28.405 | 833,485 |

Deploy logistic: best validation AP plus materially lower latency and
small artifact. Threshold/calibration use separate calibration/validation partitions;
test stays natural-prevalence and is used after selection. See PREDICTION_REPORT for
confusion matrices, probability reliability and false alarms/misses. Batch latency is
model-only; full prepared decision timing also exists in episode-level comparisons.

## RL specification and actual training
143 normalized observations:90 sector values +8 globals +45 unit values. Standard risk
channels=0; predictive risk from frozen trained model. Same architecture/reward/actions.
Actions0..26 assign engine/sector,27..29 refill,30..32 hold,33 maintain; unavailable
actions are safe invalid no-ops, not masked DQN actions. Existing operational safety
remains, with no greedy strategic override. Details in AI_ARCHITECTURE.md.

Reward: -100ΔD/F -5ΔL/F -.0002ΔW -.0001T -.02I -.005A +5(1-D_final/F)E.
D historical damage, L fuel loss, W water, T net travel, I invalid, A reassignment,
F forest cell count, E episode end. Fire-free after scheduled ignitions or80% damage
terminates;300ticks truncates. Four ticks/decision. No extinguishment farming bonus.
64x64 CPU MLP, gamma.98, lr.0005, batch64, buffer20k, target update500, training every4,
epsilon1→.05 over60%; PyTorch CPU-only and2 torch threads. Independent instances/fits.

| Policy | Decisions | Physical training ticks | Seconds | Decisions/s | RSS MiB | Chosen step | Validation return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dqn | 12,000 | 47,703 | 277.32 | 43.27 | 344.6 | 10,000 | -30.007 |
| predictive | 12,000 | 47,706 | 351.54 | 34.14 | 391.1 | 10,000 | -35.014 |

Validation selects best mean return on20000..20003, never final test. Actual parameter
updates/checkpoint loading/finite Q values verified. Full training logs/curves saved.
Aggregate CPU utilization was not continuously sampled; thread budget/RSS/throughput
are reported rather than invented. Timing includes validation and development contention.

## Preliminary final comparison
12 unseen scenarios each, identical resources/exogenous schedule/fire samples;60 episodes.

| Controller | Episodes | Preservation % ± SD | Water | Success | Invalid actions | Net travel | Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 12 | 67.74 ± 14.79 | 0.0 | 0.833 | 0.00 | 0.00 | -29.853 |
| traditional | 12 | 74.80 ± 13.22 | 626.0 | 1.000 | 0.00 | 403.67 | -22.321 |
| random | 12 | 67.78 ± 14.75 | 38.7 | 0.833 | 27.33 | 119.42 | -30.386 |
| dqn | 12 | 68.98 ± 14.78 | 144.0 | 0.833 | 28.83 | 72.58 | -29.132 |
| predictive | 12 | 69.48 ± 14.92 | 11.3 | 0.833 | 14.33 | 2.92 | -28.256 |

Inspect experiments/controllers.json for every episode, containment and measured latency.
Success is defined fire-free status, not proof of successful intervention; natural fuel
exhaustion can produce it. Preservation is primary. One training seed per policy and
wide paired uncertainty preclude a scientific superiority claim.

## Integration and tests
**61 tests passed**, zero failures/errors; all45 original tests kept.
Short genuine training/resume, both checkers, actual deployments and no-render imports
were verified. Compileall and pip check passed. Headless learned mode and recording ran.
Actual native Intel Iris Xe checks exercise heatmap, inspector, all modes/reset/replay:

| Mode | Frames | Mean FPS | p95 ms | Constructor startup s | RSS MiB before → after |
| --- | ---: | ---: | ---: | ---: | --- |
| traditional | 900 | 42.61 | 23.32 | 1.76 | 440.3 → 446.2 |
| dqn | 900 | 41.47 | 24.70 | 7.93 | 534.4 → 526.9 |
| predictive | 900 | 43.98 | 24.38 | 9.67 | 532.4 → 528.7 |

Captures: output/ai_dqn.png, output/ai_predictive.png, and traditional capture when run.
Plots: experiments/plots/calibration.png, prediction_curves.png, prediction_0..2.png,
learning_curves.png and controllers.png. Reports use actual artifacts only.

## Problems resolved and remaining work
Resolved late CPU-PyTorch/OpenGL DLL initialization by loading torch first; retained
native renderer. Added version/digest gating, detached nested AI snapshots, clock
alignment and forecast invalidation. Cached unchanged UI text after measuring overhead.
No unrelated system/project files changed. Recovery checkpoint preserves Milestone01.

Policies remain weak/unstable and often choose invalid/passive actions.12k decisions is
an exploratory budget, not convergence. Global probabilities inherit simulator bias,
calibration has limited high-risk resolution, and the nine-sector observation loses
spatial detail. Only one training seed per DQN,12 final scenarios and short native tests.
Manual pointer usability, hours-long soak, exact uninterrupted resume, calibrated
physics and real wildfire performance are unverified. Records retain bounded history,
and cached forecasts are explicitly tick-labeled. No natural-language rationale is fabricated.

## Run and reproduce
Existing .venv/models are ready; normal launch performs inference, not training.
requirements.lock.txt retains CPU index and all tested dependency versions. Fresh
training protects existing runs; use --resume or --directory for another experiment.
Refitting predictor invalidates the deployed predictive policy digest until retrained.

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


## Milestone03 recommendation
Keep these12 final seeds as a published exploratory result, not a tuning target. Add
new validation/final reserves and multiple training seeds; investigate longer budgets,
observation/action availability encoding and principled reward/curriculum changes.
Measure exact travel/reassignment/CPU usage, interval sensitivity and high-risk calibration;
then perform controlled statistical comparisons and longer GUI/memory tests. Preserve
the competent traditional baseline and report negative results transparently.
