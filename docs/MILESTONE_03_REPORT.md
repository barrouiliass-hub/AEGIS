# Milestone 03 delivery report

Selected **Maskable PPO** for both final learned controllers. Built a shared route-backed
action space, preventive wetting and a more informative observation. Trained six independent
CPU checkpoints with **150,528 total decisions** and **598,740 physical training ticks**.

On the same 32 reserved terrains, standard 65.02%, predictive 64.58%, traditional 72.92%. The paired predictive-minus-standard
difference was **-0.44 percentage points** (95% crossed-bootstrap interval
**[-2.60, +1.95]**). Evidence for a preservation benefit from the forecast remains
inconclusive. Both learned variants achieved greater mean preservation than feasible random
allocation on this sample and issued zero invalid commands. The traditional dispatcher
preserved more forest than either learned policy. Predictive PPO wetted more cells and
extinguished fewer cells than standard PPO on average.

## Audit and decision

Reran 61 baseline tests, verified the installed CPU stack, inspected the old models and
screenshots and created a ZIP recovery point. `RL_DIAGNOSIS.md` quantifies the original
passivity and rejections. We preserved the historical reports, policy checkpoints and
evaluation records. The new experiments live under `experiments/m03`.

Three candidates received 4,608 decisions each, using the same observation/action/reward
schema and the same eight validation terrains. Improved DQN observed feasibility indicators
while still exploring all 61 commands. Maskable PPO applied feasibility during rollouts
and inference. Plain PPO reached the best early checkpoint. The staged version scored
higher at both later checks and maintained zero invalid actions. We chose staged PPO on
this bounded evidence. This is a joint comparison of learning algorithm and masking,
and does not separately identify each effect. Adding a longer controlled ablation is a
future experiment. The short curriculum was held equal for both final variants.

| Probe | At 2,048 | At 4,096 | At 4,608 | Invalid actions at best checkpoint, mean |
| --- | ---: | ---: | ---: | ---: |
| dqn-flat | 58.53% | 57.85% | 57.97% | 34.12 |
| ppo-flat | 65.03% | 59.99% | 58.35% | 0.00 |
| ppo-staged | 58.56% | 63.51% | 63.43% | 0.00 |

## Final training

| Run | Decisions | Physical ticks | Wall s | Decisions/s | Process CPU s | End RSS MiB | Selected decision | Validation preservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| predictive-137 | 25,088 | 99,759 | 829.8 | 30.2 | 809.7 | 372.1 | 16,384 | 64.90% |
| predictive-211 | 25,088 | 99,796 | 833.6 | 30.1 | 812.4 | 375.2 | 8,192 | 62.90% |
| predictive-71 | 25,088 | 99,800 | 834.0 | 30.1 | 812.6 | 375.0 | 25,088 | 64.24% |
| standard-137 | 25,088 | 99,788 | 754.6 | 33.2 | 735.1 | 334.2 | 8,192 | 64.78% |
| standard-211 | 25,088 | 99,808 | 754.2 | 33.3 | 736.2 | 331.9 | 25,088 | 67.36% |
| standard-71 | 25,088 | 99,789 | 756.4 | 33.2 | 736.8 | 333.9 | 25,088 | 64.54% |

The 25,088-decision budget per seed covered 49 PPO rollouts. Six concurrent CPU runs
had bounded memory, and no model imported Panda3D during training. Wall times include
validation and concurrent workload. Checkpoint metadata freeze all selections before
the final-terrains evaluation. Deployment chooses standard-211.zip
and predictive-137.zip on validation. The file map and README
give commands for new experiments and resume. Saving the optimizer and weights does
not reproduce an interrupted episode exactly.

## Visual and technical delivery

The renderer keeps Panda3D and uses procedurally shaded relief, varied vegetation,
river/road materials, a soil cross section, labelled vehicles, pooled fire/smoke and
actual discharge traces. The dashboard has presentation mode, synchronized live
comparison, sector/path toggles, seven evidence plots and two benchmark views. Risk
overlays show an actual timestamp, probability scale and optional opacity. The inspector
shows real PPO probabilities and critic estimates. It reads historical DQN recordings too.

Final pytest passed **70 tests**. Native low/medium/high averaged
82.8/50.4/41.7 FPS.
The medium test ran 3,600 frames with real model updates. See
FINAL_VALIDATION_REPORT for startup, RSS, latency, frame-time spikes and unverified work.
FINAL_BENCHMARK_REPORT includes the same-reserve comparison to the original policies,
precise intervals, actual distance, and resources. The final data do not establish a
predictive preservation advantage. Avoid retuning against the now-inspected final reserve.
