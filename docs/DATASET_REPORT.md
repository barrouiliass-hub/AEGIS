# Synthetic dataset report — 2026-12-05

Actual generated file: data/wildfire.npz; full manifest data/wildfire.json.
841,569 cell observations from 86 complete
terrain-seed groups. Generation took 23.728 seconds. Compressed file
24,534,645 bytes; feature/label/group array payload
118,661,229 bytes (excluding Python/temporary arrays).
Every partition has zero missing and invalid/nonfinite feature entries. Float32 features,
uint8 labels and int32 terrain-seed groups. No cell-wise random train/test split.

| Partition | Scenarios | Terrain seeds | Rows | Positive | Negative | Natural prevalence |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| train | 48 | 1000–1047 | 469,092 | 3,547 | 465,545 | 0.00756 |
| calibration | 10 | 3000–3009 | 98,192 | 606 | 97,586 | 0.00617 |
| validation | 12 | 4000–4011 | 117,406 | 832 | 116,574 | 0.00709 |
| test | 16 | 5000–5015 | 156,879 | 921 | 155,958 | 0.00587 |

Observations at ticks0,4,8,12,20,30,40. Each scenario has varied wind, moisture, fuel,
three ignitions and seed-specific elevation/vegetation. Half are collected after prior
traditional intervention. Labels are independently seeded, detached, full five-tick
fire-only rollouts preserving current protection/fuel and assuming constant weather.
Eligible healthy forest cells with positive fuel/protection=0 are labeled1 if burning
at least once during t+1..t+5, otherwise0. Already burning/burned/suppressed/water/roads
are excluded. Previously affected but currently healthy cells can re-ignite; labels
therefore inspect future status rather than only the historical-bit change. Partial
horizons are rejected, not silently negative. Future arrays/RNG values are never features.

Training retains all natural negatives. A balanced-subsample forest candidate investigates
weighting without changing validation/test prevalence. Calibration uses separate seeds.
There is no mandatory external dataset. Full feature definitions/scales are in
AI_ARCHITECTURE.md; schema aegis-features-v1-6c7349bc6ccf is persisted and checked at inference.

Actual training-feature distributions:

| Feature | Min | Max | Mean |
| --- | ---: | ---: | ---: |
| fuel | 0.0048026 | 0.98146 | 0.70103 |
| density | 0.15 | 1 | 0.6525 |
| moisture | 0.0094286 | 0.52955 | 0.25716 |
| elevation | 0 | 1 | 0.33167 |
| slope_x | -0.39647 | 0.43221 | 0.0034055 |
| slope_y | -0.31749 | 0.40707 | 0.003641 |
| fire_distance | 0.05 | 1 | 0.64723 |
| wind_x | -0.9999 | 0.9992 | -0.10964 |
| wind_y | -0.99997 | 0.99763 | -0.0062178 |
| wind_speed | 0.0013561 | 0.36856 | 0.17683 |
| fire_mean_3 | 0 | 0.88889 | 0.0050682 |
| fire_mean_7 | 0 | 0.63265 | 0.007908 |
| fire_mean_11 | 0 | 0.50413 | 0.0092757 |
| intensity_mean_3 | 0 | 0.75333 | 0.0035252 |
| intensity_mean_7 | 0 | 0.55531 | 0.005854 |
| fuel_mean_7 | 0.06855 | 0.92777 | 0.57703 |
| water_mean_7 | 0 | 0.38776 | 0.040804 |
| suppression_mean_7 | 0 | 0.14796 | 0.00027992 |
| fire_1_-1_-1 | 0 | 1 | 0.007037 |
| fire_1_-1_0 | 0 | 1 | 0.006099 |
| fire_1_-1_1 | 0 | 1 | 0.0059477 |
| fire_1_0_-1 | 0 | 1 | 0.0059114 |
| fire_1_0_1 | 0 | 1 | 0.0048178 |
| fire_1_1_-1 | 0 | 1 | 0.0059967 |
| fire_1_1_0 | 0 | 1 | 0.0049329 |
| fire_1_1_1 | 0 | 1 | 0.0048754 |
| fire_3_-1_-1 | 0 | 1 | 0.011689 |
| fire_3_-1_0 | 0 | 1 | 0.01058 |
| fire_3_-1_1 | 0 | 1 | 0.0089748 |
| fire_3_0_-1 | 0 | 1 | 0.0098254 |
| fire_3_0_1 | 0 | 1 | 0.0070562 |
| fire_3_1_-1 | 0 | 1 | 0.0099447 |
| fire_3_1_0 | 0 | 1 | 0.0083459 |
| fire_3_1_1 | 0 | 1 | 0.0078343 |

Generation is deterministic for identical seeds/configuration/dependencies. Tests compare
independent generated datasets, group disjointness, incomplete horizons, label masks,
re-ignition labels, feature consistency and live-state/RNG isolation. A single rollout
per cell/state produces noisy binary outcomes; more rollout replicates and a broader
scenario family are sensible future work. Synthetic data does not validate natural fire.
