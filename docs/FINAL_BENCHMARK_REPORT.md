# Final benchmark report

On the same 32 reserved terrains, standard 65.02%, predictive 64.58%, traditional 72.92%. The paired predictive-minus-standard
difference was **-0.44 percentage points** (95% crossed-bootstrap interval
**[-2.60, +1.95]**). Evidence for a preservation benefit from the forecast remains
inconclusive. Both learned variants achieved greater mean preservation than feasible random
allocation on this sample and issued zero invalid commands. The traditional dispatcher
preserved more forest than either learned policy. Predictive PPO wetted more cells and
extinguished fewer cells than standard PPO on average.

## Experimental design

Training terrains are 41000–41127. Candidate validation used 42000–42007 and final
checkpoint selection used 42000–42011. Final terrains 43000–43031 were reserved before
tuning. Each learned variant has independent training seeds 71, 137 and 211 with the
same budget, observation processing, masking, reward and curriculum. The only model
input difference is the forecast features. The best checkpoint for each run was
selected by mean validation preservation. The GUI checkpoint for each variant was
also selected on validation before opening the final reserve.

The final experiment ran **320 episodes**: 32 for each of four
baselines and 96 per learned variant across three training seeds. Every strategy starts
with the same resources, terrain, fuel, weather and initial fire schedule for a given
terrain seed. It receives the same weather change at tick 40 and ignition attempts at
tick 80. The fire RNG consumes a full-grid draw each tick even when interventions
diverge. Episode limits are 300 physical ticks and decisions span up to four ticks.
The feasible random control uses the same 61 options and mask as PPO. The unrestricted
random control samples uniformly from the 61 commands, including unavailable actions.

## Reserved results

| Strategy | Terrains | Episodes | Preserved % ± terrain SD | Water units | Extinguished | Wettings | Invalid | Actual travel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 32 | 32 | 63.42 ± 14.47 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| traditional | 32 | 32 | 72.92 ± 12.91 | 734.75 | 47.28 | 0.00 | 0.00 | 432.50 |
| random_all | 32 | 32 | 63.65 ± 14.69 | 65.00 | 2.34 | 3.47 | 39.25 | 200.81 |
| random_feasible | 32 | 32 | 64.06 ± 14.77 | 186.50 | 6.34 | 10.41 | 0.00 | 344.12 |
| standard | 32 | 96 | 65.02 ± 14.54 | 256.25 | 11.77 | 8.92 | 0.00 | 213.65 |
| predictive | 32 | 96 | 64.58 ± 14.44 | 263.25 | 7.90 | 17.75 | 0.00 | 223.92 |

| Strategy | Fuel lost | Fire-active ticks | Accepted assignments | Reassignments | Mean mission return | Median model-call ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 396.35 | 245.2 | 0.00 | 0.00 | -34.56 | 0.000 |
| traditional | 284.80 | 199.9 | 0.00 | 0.00 | -24.32 | 0.000 |
| random_all | 393.84 | 242.4 | 20.09 | 5.97 | -37.49 | 0.011 |
| random_feasible | 389.17 | 240.3 | 52.50 | 21.91 | -33.99 | 0.035 |
| standard | 377.57 | 237.1 | 52.39 | 22.55 | -32.93 | 0.917 |
| predictive | 382.67 | 240.3 | 58.03 | 25.82 | -33.42 | 0.895 |

Travel counts actual successful waypoints. The assignment fields are strategic-command
counts. The original traditional algorithm dispatches inside its operational loop, so
its internal assignment counts are outside that instrument. The traditional model-call
column times the nominal comparison action selection and does not measure its internal
greedy allocation. Comparisons include actual module and prepared-policy times separately
in the validation report. The full episode records contain means, medians, outcome counts,
per-action frequencies, reward components and containment ticks for qualifying episodes.

| Strategy | Low-damage containment | Higher-damage fire termination | Severe destruction | Timeout |
| --- | ---: | ---: | ---: | ---: |
| none | 3 | 22 | 0 | 7 |
| traditional | 4 | 25 | 0 | 3 |
| random_all | 3 | 24 | 0 | 5 |
| random_feasible | 3 | 23 | 0 | 6 |
| standard | 8 | 71 | 0 | 17 |
| predictive | 8 | 73 | 0 | 15 |

Containment means fire-free after the scheduled ignition window with ≤10% historical
damage. It can occur naturally. Effective vehicle suppression and preventive wetting
are separate counts. Physical quantities remain in simulation units. The primary metric
is undamaged share of the initially combustible forest.

## Paired uncertainty

We resampled paired training-seed rows and terrain columns 6,000 times. This preserves
common terrain conditions and model-seed pairing. The per-training-seed mean differences
were +2.04 pp, -1.90 pp, -1.46 pp. Scenario-level SD of the
seed-averaged paired differences was 2.52 pp, and the standardized
paired effect was -0.176. Three independent training seeds
still limit the precision of this interval. Traditional led both learned policies in this
synthetic study. Full paired intervals against traditional are in `final_benchmark.json`.

## Historical checkpoints on the same reserve

The original two single-seed checkpoints were assessed separately after final selection,
using their original 34-command semantics and current shared vehicle safety instrumentation.
This comparison supports operational conclusions. It cannot isolate the effects of the
algorithm, action schema, shaping, curriculum and budget because those changed together.

| Policy | Preserved % | Water units | Invalid | Actual travel |
| --- | ---: | ---: | ---: | ---: |
| M02 standard DQN | 65.17 | 143.75 | 30.16 | 69.41 |
| M02 predictive DQN | 64.09 | 58.75 | 14.22 | 7.00 |
| M03 standard PPO | 65.02 | 256.25 | 0.00 | 213.65 |
| M03 predictive PPO | 64.58 | 263.25 | 0.00 | 223.92 |

An older 12-terrain experiment used a different test pool and a different travel metric.
Preservation there was 68.98% for
standard DQN and 69.48% for
predictive DQN. Those percentages are historical and should be interpreted separately.

## Forecast scope and suggested interpretation

The unchanged five-tick Logistic Regression predictor had held-out AP 0.4695,
F1 0.4752, Brier 0.004005 and ROC-AUC
0.9936. It uses its original fitted probabilities.
Candidate observations include current target costs and local forecast context. Longer
routes are one plausible reason a five-tick lead may be insufficient. The measured
weighted route cost uses distance and slope, so it is a proxy for travel time.

| Strategy | Median of episode mean route cost | Episodes with mean cost >5, among accepted target episodes |
| --- | ---: | ---: |
| random_feasible | 12.76 | 100.0% |
| standard | 9.72 | 97.9% |
| predictive | 9.97 | 96.9% |

A longer forecast horizon was not fitted or tested. We kept this predictor fixed to
preserve the standard-versus-predictive comparison. Future experiments could improve
credit assignment and test longer usable lead times against a new reserve. The observed
effect applies to the simulation, resource assumptions, and training budget here.

Plots and episode records are in `experiments/m03/index.html` and `experiments/m03/plots/`.
