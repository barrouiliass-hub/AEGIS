# AEGIS 2.0 benchmark report

**Recommended controller: Traditional.** On 24 reserved terrains, traditional dispatch,
the behavior clone and hybrid PPO each preserved **75.76%**.
The explicit rollout planner preserved **75.06%**. Replaying the
chosen policies reproduced every primary outcome and logged 758
hybrid decisions, all selecting Traditional dispatch, with 0 fallbacks.
The actor parameters changed in both training seeds. Fine-tuning did not change greedy behavior or
improve preservation. The simpler controller avoids the extra candidate construction and inference.

Terrain keys 52200–52223 were reserved before tuning. Every controller receives matching terrain, ignitions,
weather changes, resources and full-grid fire draws under the same 300-tick horizon. Each table row is a
mean of 24 paired episodes. Confidence intervals use 5,000 bootstrap resamples of terrain differences.
Only one validation-selected checkpoint per learned variant enters this reserve. Training-seed sensitivity
was assessed on validation. The zero interval for the hybrid describes exactly equal observed paired outcomes,
with no implication about every possible policy, terrain distribution or real wildfire.

| Strategy | Forest preserved | SD (pp) | Water u | Extinguished | Wettings | Paired Δ vs. traditional, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| No intervention | 65.39% | 14.47 | 0.0 | 0.0 | 0.0 | -10.37 [-13.37, -7.24] |
| Traditional | 75.76% | 12.89 | 616.3 | 40.1 | 0.0 | — |
| Standard learned | 66.91% | 14.86 | 243.0 | 10.9 | 8.5 | -8.85 [-11.94, -5.80] |
| Predictive learned | 65.71% | 14.54 | 233.7 | 0.8 | 28.3 | -10.04 [-13.06, -6.92] |
| Periodic traditional | 69.12% | 13.83 | 516.3 | 31.9 | 0.0 | -6.64 [-9.64, -3.87] |
| Coordinated | 69.97% | 14.10 | 471.0 | 28.2 | 0.0 | -5.79 [-8.11, -3.56] |
| Predictive fleet | 69.92% | 14.31 | 442.3 | 26.9 | 0.0 | -5.84 [-8.92, -3.05] |
| Mixed fleet | 70.08% | 15.06 | 494.0 | 29.3 | 2.3 | -5.68 [-8.56, -3.09] |
| Rollout planner | 75.06% | 13.46 | 473.3 | 30.8 | 0.1 | -0.69 [-1.46, -0.05] |
| Cloned strategy selector | 75.76% | 12.89 | 616.3 | 40.1 | 0.0 | +0.00 [+0.00, +0.00] |
| Hybrid PPO selector | 75.76% | 12.89 | 616.3 | 40.1 | 0.0 | +0.00 [+0.00, +0.00] |

| Strategy | Fuel lost | Active ticks | Actual travel | Idle unit-ticks | Assignments | Completed targets | Invalid | Fallback | Controller ms per tick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No intervention | 359.6 | 235.4 | 0.0 | 706.1 | 0.0 | 0.0 | 0.00 | 0.00 | 0.00 |
| Traditional | 245.9 | 169.3 | 363.0 | 93.9 | 75.3 | 40.1 | 0.00 | 0.00 | 0.16 |
| Standard learned | 341.8 | 226.9 | 194.9 | 444.2 | 45.0 | 19.5 | 0.00 | 0.00 | 1.38 |
| Predictive learned | 356.4 | 233.8 | 199.5 | 462.4 | 56.2 | 29.0 | 0.00 | 0.00 | 2.02 |
| Periodic traditional | 313.7 | 225.0 | 347.8 | 251.6 | 70.8 | 31.9 | 0.00 | 0.00 | 0.11 |
| Coordinated | 308.1 | 213.2 | 295.8 | 278.9 | 64.1 | 28.2 | 0.00 | 0.00 | 0.56 |
| Predictive fleet | 308.2 | 209.4 | 301.2 | 260.7 | 61.3 | 26.9 | 0.00 | 0.00 | 1.13 |
| Mixed fleet | 306.6 | 206.9 | 323.2 | 227.3 | 63.2 | 31.6 | 0.00 | 0.00 | 1.13 |
| Rollout planner | 255.4 | 177.2 | 305.7 | 192.1 | 63.9 | 30.9 | 0.00 | 0.00 | 11.71 |
| Cloned strategy selector | 245.9 | 169.3 | 363.0 | 93.9 | 75.3 | 40.1 | 0.00 | 0.00 | 1.45 |
| Hybrid PPO selector | 245.9 | 169.3 | 363.0 | 93.9 | 75.3 | 40.1 | 0.00 | 0.00 | 1.51 |

| Strategy | Decision median ms | Inference median ms | End RSS MiB |
| --- | ---: | ---: | ---: |
| No intervention | — | — | 224.65 |
| Traditional | — | — | 225.31 |
| Standard learned | — | 4.97 | 340.29 |
| Predictive learned | — | 7.93 | 372.74 |
| Periodic traditional | 0.46 | — | 370.41 |
| Coordinated | 2.87 | — | 372.34 |
| Predictive fleet | 6.18 | — | 373.32 |
| Mixed fleet | 6.28 | — | 373.45 |
| Rollout planner | 60.48 | — | 372.67 |
| Cloned strategy selector | 7.38 | 1.00 | 373.46 |
| Hybrid PPO selector | 7.76 | 1.07 | 373.40 |

Latency values average the within-episode medians. RSS is the end-of-episode process measurement,
which includes previously loaded models in the benchmark process. The raw rows include episode duration. Assignment
counts track newly issued targets, while completions measure actual extinguishment and wetting. Natural
fire termination does not count as a completed response. Resource units and distance are simulated.

Open `experiments/m04b/index.html` for the offline benchmark center, plots, forecast comparison, and 264 episode records.
