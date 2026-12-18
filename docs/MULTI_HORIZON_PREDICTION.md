# Multi-horizon forecast evidence

Training uses 223,510 eligible examples from 32 terrains. Validation
and test use different terrain groups. Labels come from one detached 30-tick branch per observed snapshot,
sampled at 5, 15 and 30. The trained five-tick logistic model is preserved. Fifteen and thirty are independent fits.

| Ticks | Test AP | F1 | Brier | Positives |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.4880 | 0.4936 | 0.00387 | 493 |
| 15 | 0.7398 | 0.6766 | 0.01065 | 1,951 |
| 30 | 0.7965 | 0.7062 | 0.02188 | 4,513 |

The same test has 84,231 eligible records at each horizon, with different
positive prevalence. The fitted cumulative probabilities crossed on 0.09%
of those rows. The app labels actual horizons, timestamps and assumptions. Reports do not rank horizons
by AP as though the target events had identical prevalence.
