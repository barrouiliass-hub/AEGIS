# Milestone 04B delivery report

**Recommended controller: Traditional.** On 24 reserved terrains, traditional dispatch,
the behavior clone and hybrid PPO each preserved **75.76%**.
The explicit rollout planner preserved **75.06%**. Replaying the
chosen policies reproduced every primary outcome and logged 758
hybrid decisions, all selecting Traditional dispatch, with 0 fallbacks.
The actor parameters changed in both training seeds. Fine-tuning did not change greedy behavior or
improve preservation. The simpler controller avoids the extra candidate construction and inference.

## Selected architecture and initial evidence

The workspace had no 04A implementation or experimental artifacts. We created a 252-file recovery checkpoint,
kept all historical evidence, and executed new foundation validation. Traditional led both versions. The
first planner held fixed orders and yielded 70.47%; its corrected
version allows normal reference dispatch through a six-tick selection block and yielded
73.06%. Traditional reached
76.42% on those 12 terrains. We tested a single principal
hybrid architecture, imitating expert fleet-strategy choices and then fine-tuning with genuine Maskable PPO.
The expert permits a rollout override only when both paired futures sustain the alternative and mean benefit
clears the configured margin. Residual policies and learned terminal values were not implemented.

## Expert data and actual training

870 demonstrations on 24 training terrains and 311
demonstrations on eight separate imitation-validation terrains. Of the training rows,
827 selected Traditional. On 12 separate controller validation terrains,
feasible random strategies gave 77.47%, the actual teacher gave
79.43%, and traditional gave 79.61%.
The greedy clone scored 79.61% in seed 71 and
79.61% in seed 137. The uneven labels and the reference's strength made
greedy imitation favor Traditional on every observed controller-validation decision. Masked PPO updated real
parameters. Each checkpoint at 512, 1,024 and 1,536 decisions matched reference preservation on validation.

| Training seed | Clone validation-loss checkpoint epoch | Cross entropy | Expert agreement |
| --- | ---: | ---: | ---: |
| 71 | 6 | 0.1516 | 96.46% |
| 137 | 20 | 0.1510 | 96.46% |

Traditional was labeled in 300 of 311 imitation-validation rows. Its constant agreement also rounds to 96.46%,
so the accuracy alone showed no generalization to the teacher's rare override decisions.

| Training seed | Actual PPO decisions | Physical ticks | Wall s incl. validation | End RSS MiB | Actor weight L2 change after 1,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 71 | 1,536 | 9,115 | 49.9 | 388.2 | 0.0278 |
| 137 | 1,536 | 9,120 | 48.5 | 389.7 | 0.0206 |

Both seeds ran within the configured 240-second and 1 GiB training guards. The conditional adoption rule was
at least +0.5 preservation points or at most 0.5 points lower with at least 20% water/dispatch savings.
The trained policy met neither criterion. Traditional was frozen as the launcher choice before final testing.

## Application and educational delivery

The 5/15/30-tick models feed the overlay and arrival-aware fleet plans. Explorer records expose plan choices,
objective values, available alternatives, route/ETA, actor probabilities, fallback, and the observed next interval.
Live comparison matches the traditional controller, the strongest historical learned policy, and the new hybrid
on a single viewport. The two medium native runs averaged 36.4 and 19.5 FPS.
Low quality and a slower benchmark cadence averaged 75.0 FPS with occasional rollout pauses.
Actual samples, plots, walkthroughs and
code guides are included, alongside the old application modes. Final regression count is 77.
The result supports a practical recommendation and a negative learning result under the tested design; it
does not establish that all possible expert-assisted RL methods are ineffective.
