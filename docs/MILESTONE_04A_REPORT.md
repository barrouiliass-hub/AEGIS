# Milestone 04A foundation reconstructed during 04B

The starting workspace contained no 04A reports, implementation or trained long-horizon model.
These are newly executed foundation experiments on **12 validation terrains** (51000–51011).
They precede 04B training and use a separate seed range from the final reserve.

| Controller | Initial fixed-order protocol preservation |
| --- | ---: |
| No intervention | 67.89% |
| Traditional | 76.42% |
| Periodic traditional | 72.96% |
| Coordinated | 71.50% |
| Predictive fleet | 71.20% |
| Mixed fleet | 71.92% |
| Rollout planner | 70.47% |

Allowing reference strategy dispatch between decisions increased the rollout planner from
70.47% to 73.06%.
Traditional remained at 76.42%. The stronger reference
therefore anchors the expert teacher. Long-horizon model evidence is in MULTI_HORIZON_PREDICTION.
