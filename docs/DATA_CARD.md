# Synthetic ignition data

An observation is one eligible cell in a forest snapshot. A cell is eligible when it is healthy, combustible and free of temporary protection. A detached simulator runs fire without new intervention at constant weather. The label is 1 if the cell burns at least once by the chosen horizon and 0 otherwise. Future arrays and future randomness are outside the input. A previously affected but currently healthy eligible cell can re-ignite.

The 34 features are ordered and versioned in [features.py](../aegis/prediction/features.py).

| Count | Features |
| ---: | --- |
| 10 | Absolute cell fuel, vegetation density, moisture, elevation, slopes along X and Y, distance to fire, wind X and Y components, and wind speed |
| 8 | Neighborhood mean burning fractions at widths 3, 7 and 11, mean intensity at widths 3 and 7, and mean fuel, water and suppression at width 7 |
| 16 | Burning indicators in eight directions at distances of one and three cells |

## Scenario partitions

| Dataset | Partition | Terrain seeds | Rows |
| --- | --- | --- | ---: |
| Original 5-tick | Training | 1000–1047 | 469,092 |
| Original 5-tick | Calibration | 3000–3009 | 98,192 |
| Original 5-tick | Validation | 4000–4011 | 117,406 |
| Original 5-tick | Test | 5000–5015 | 156,879 |
| Multi-horizon | Training | 46000–46031 | 223,510 |
| Multi-horizon | Validation | 46100–46107 | 56,023 |
| Multi-horizon | Test | 46200–46211 | 84,231 |

The newer observations each carry three cumulative labels. Their held-out sets have 493, 1,951 and 4,513 positives at 5, 15 and 30 ticks respectively. The 5-tick model was already fitted and reused. The 15- and 30-tick models are separate fits that can occasionally give crossing probabilities. The data represent simulated ignition under the recorded assumptions.

The original matrices are regenerated with `python lab.py dataset`. Inspect the [manifest](../data/wildfire.json) and [source](../aegis/prediction/dataset.py). Run the [multi-horizon data and fitting script](../tools/m04_forecasts.py) in an isolated checkout to regenerate that experiment. See [reproduction](REPRODUCIBILITY.md), the [original dataset report](DATASET_REPORT.md) and [multi-horizon metrics](../experiments/m04a/forecast-metrics.json).
