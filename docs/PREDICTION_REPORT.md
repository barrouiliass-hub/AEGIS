# Prediction training and evaluation — 2026-12-05

Both approved model families genuinely fitted data/wildfire.npz. Total fit/evaluation
pipeline wall time 235.13s. Natural-prevalence Logistic Regression
uses train-only StandardScaler, C=1, max_iter400, seed42. Forest variants use64 trees,
depth12, leaf minimum12, max_features .7, n_jobs2, seed42; one is unweighted, one uses
balanced_subsample. FrozenEstimator sigmoid calibration fits only calibration seeds.
Calibration choice minimizes validation Brier, threshold maximizes validation F1 and
deployment model maximizes validation AP. All decisions freeze before final test.

| Model | Validation AP | Test AP | Precision | Recall | F1 | ROC-AUC | Brier | 1600-row median ms | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic | 0.4699 | 0.4695 | 0.4063 | 0.5722 | 0.4752 | 0.9936 | 0.004005 | 1.771 | 2,360 |
| forest | 0.4580 | 0.4661 | 0.3863 | 0.5700 | 0.4605 | 0.9928 | 0.004022 | 31.982 | 1,382,989 |
| forest_balanced | 0.4407 | 0.4400 | 0.3483 | 0.5993 | 0.4405 | 0.9923 | 0.004310 | 28.405 | 833,485 |

**Selected deployment: logistic**. The logistic model has higher
validation AP and much lower latency than either tested forest. This evidence supports
the simpler approved model rather than choosing Random Forest for its name. Its test
AP is 0.4695; climatological
AP is 0.005871 and Brier
0.005839. Full confusion matrices,
thresholds, reliability bins, calibration comparisons and timings are in
models/prediction/evaluation.json. All artifacts include features/schema/horizon and
fitted preprocessing. Deployment paths are trusted local files.

Selected logistic threshold 0.267316;
confusion matrix [[TN,FP],[FN,TP]] =
[[155188, 770], [394, 527]]. Its sigmoid calibration
did not improve validation Brier, so original probabilities are deployed. Weighting
badly worsened raw forest calibration; sigmoid correction improved it, but its final
AP/Brier still did not win selection. Natural class prevalence makes global Brier and
ROC look favorable; PR/F1/spatial errors remain necessary. Quantile reliability bins
merge tied zero forest outputs, limiting high-risk resolution.

Batch timing includes model.predict_proba on1600 rows, not feature extraction. Real
prepared RL-decision and native overlay timings are separately measured in the training
and milestone reports. PredictionService caches by all current state arrays/weather,
uses the identical extractor, masks ineligible cells and never consumes live RNG.
Weather/ignition invalidate cached displayed forecasts; regular display refresh is
controlled by simulation ticks. Predictive policy metadata binds its predictor digest.

Actual plots: experiments/plots/calibration.png, prediction_curves.png and prediction_0,
prediction_1,prediction_2.png. The spatial examples are the first reserved test scenarios,
not selected by score. They show current fire, learned probability and independent future
ignitions with false-alarm circles and missed-ignition crosses. These are stochastic
counterfactual outcomes, not guaranteed live futures. tools/prediction_evaluate.py
reloads artifacts and reproduced AP without fitting or changing thresholds.
