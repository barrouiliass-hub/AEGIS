"""Create auditable milestone reports from completed experiment artifacts."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads((ROOT/path).read_text())


def write(name,text):
    (ROOT/'docs'/name).write_text(text.strip()+'\n',encoding='utf-8')


dataset=read('data/wildfire.json');prediction=read('models/prediction/evaluation.json')
comparison=read('experiments/controllers.json');train={m:read(f'models/{m}/metadata.json') for m in ('dqn','predictive')}
selection={m:read(f'models/{m}/best_selection.json') for m in train}
graphics={m:read(f'output/ai_graphics_{m}.json') for m in ('traditional','dqn','predictive') if (ROOT/f'output/ai_graphics_{m}.json').exists()}
suite=ET.parse(ROOT/'output/milestone02_tests.xml').getroot().find('testsuite')
assert int(suite.attrib['failures'])==0 and int(suite.attrib['errors'])==0
partitions=dataset['partitions'];rows=sum(p['rows'] for p in partitions.values())
part_table='\n'.join(f"| {name} | {len(p['seeds'])} | {p['seeds'][0]}–{p['seeds'][-1]} | {p['rows']:,} | {p['positive']:,} | {p['negative']:,} | {p['prevalence']:.5f} |" for name,p in partitions.items())
features='\n'.join(f"| {name} | {partitions['train']['feature_min'][i]:.5g} | {partitions['train']['feature_max'][i]:.5g} | {partitions['train']['feature_mean'][i]:.5g} |" for i,name in enumerate(dataset['features']))
model_table='\n'.join(f"| {name} | {r['validation']['average_precision']:.4f} | {r['test']['average_precision']:.4f} | {r['test']['precision']:.4f} | {r['test']['recall']:.4f} | {r['test']['f1']:.4f} | {r['test']['roc_auc']:.4f} | {r['test']['brier']:.6f} | {r['batch_1600_ms']:.3f} | {r['bytes']:,} |" for name,r in prediction['models'].items() if name!='climatology')
comparison_table='\n'.join(f"| {mode} | {s['episodes']} | {s['preservation']['mean']*100:.2f} ± {s['preservation']['std']*100:.2f} | {s['water']['mean']:.1f} | {s['success']['mean']:.3f} | {s['invalid_actions']['mean']:.2f} | {s['travel']['mean']:.2f} | {s['reward']['mean']:.3f} |" for mode,s in comparison['summary'].items())
training_table='\n'.join(f"| {m} | {t['decisions_total']:,} | {t['simulation_ticks_this_run']:,} | {t['seconds_this_run']:.2f} | {t['decisions_per_second']:.2f} | {t['rss_mb']:.1f} | {selection[m]['decisions']:,} | {selection[m]['mean_reward']:.3f} |" for m,t in train.items())
graphics_table='\n'.join(f"| {m} | {g['frames']} | {g['fps']:.2f} | {g['p95_frame_ms']:.2f} | {g['startup_seconds']:.2f} | {g['rss_before_mb']:.1f} → {g['rss_after_mb']:.1f} |" for m,g in graphics.items())
paired=np.array([p['preservation']-s['preservation'] for p,s in zip(
    [e for e in comparison['episodes'] if e['mode']=='predictive'],
    [e for e in comparison['episodes'] if e['mode']=='dqn'])])
mean=float(paired.mean());sd=float(paired.std(ddof=1));margin=2.201*sd/np.sqrt(len(paired))
conclusion=f'''Predictive DQN preserved {comparison['summary']['predictive']['preservation']['mean']*100:.2f}%
versus standard DQN {comparison['summary']['dqn']['preservation']['mean']*100:.2f}% and traditional
{comparison['summary']['traditional']['preservation']['mean']*100:.2f}%. Paired predictive-minus-standard
difference: {mean*100:+.3f} percentage points, sample SD {sd*100:.3f}; exploratory t-based
95% interval [{(mean-margin)*100:.3f}, {(mean+margin)*100:.3f}] percentage points (12 paired seeds,
t_11≈2.201). This interval includes zero; it does not establish a prediction benefit.
Both learned policies underperform the traditional baseline. Parameter updates and
reloadable models are verified, but convergence and robust effectiveness are not.
The predictive policy is often passive; its lower water use is not evidence of optimality.'''
commands=r'''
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
'''
write('DATASET_REPORT.md',f'''# Synthetic dataset report — 2026-12-05

Actual generated file: data/wildfire.npz; full manifest data/wildfire.json.
{rows:,} cell observations from {sum(len(p['seeds']) for p in partitions.values())} complete
terrain-seed groups. Generation took {dataset['seconds']:.3f} seconds. Compressed file
{dataset['file_bytes']:,} bytes; feature/label/group array payload
{sum(p['bytes'] for p in partitions.values()):,} bytes (excluding Python/temporary arrays).
Every partition has zero missing and invalid/nonfinite feature entries. Float32 features,
uint8 labels and int32 terrain-seed groups. No cell-wise random train/test split.

| Partition | Scenarios | Terrain seeds | Rows | Positive | Negative | Natural prevalence |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
{part_table}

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
AI_ARCHITECTURE.md; schema {dataset['schema']} is persisted and checked at inference.

Actual training-feature distributions:

| Feature | Min | Max | Mean |
| --- | ---: | ---: | ---: |
{features}

Generation is deterministic for identical seeds/configuration/dependencies. Tests compare
independent generated datasets, group disjointness, incomplete horizons, label masks,
re-ignition labels, feature consistency and live-state/RNG isolation. A single rollout
per cell/state produces noisy binary outcomes; more rollout replicates and a broader
scenario family are sensible future work. Synthetic data does not validate natural fire.
''')
write('PREDICTION_REPORT.md',f'''# Prediction training and evaluation — 2026-12-05

Both approved model families genuinely fitted data/wildfire.npz. Total fit/evaluation
pipeline wall time {prediction['seconds']:.2f}s. Natural-prevalence Logistic Regression
uses train-only StandardScaler, C=1, max_iter400, seed42. Forest variants use64 trees,
depth12, leaf minimum12, max_features .7, n_jobs2, seed42; one is unweighted, one uses
balanced_subsample. FrozenEstimator sigmoid calibration fits only calibration seeds.
Calibration choice minimizes validation Brier, threshold maximizes validation F1 and
deployment model maximizes validation AP. All decisions freeze before final test.

| Model | Validation AP | Test AP | Precision | Recall | F1 | ROC-AUC | Brier | 1600-row median ms | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{model_table}

**Selected deployment: {prediction['selected']}**. The logistic model has higher
validation AP and much lower latency than either tested forest. This evidence supports
the simpler approved model rather than choosing Random Forest for its name. Its test
AP is {prediction['models']['logistic']['test']['average_precision']:.4f}; climatological
AP is {prediction['models']['climatology']['test']['average_precision']:.6f} and Brier
{prediction['models']['climatology']['test']['brier']:.6f}. Full confusion matrices,
thresholds, reliability bins, calibration comparisons and timings are in
models/prediction/evaluation.json. All artifacts include features/schema/horizon and
fitted preprocessing. Deployment paths are trusted local files.

Selected logistic threshold {prediction['models']['logistic']['test']['threshold']:.6f};
confusion matrix [[TN,FP],[FN,TP]] =
{prediction['models']['logistic']['test']['confusion_matrix']}. Its sigmoid calibration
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
''')
write('RL_TRAINING_REPORT.md',f'''# CPU DQN training and preliminary comparison — 2026-12-05

Two independent genuine SB3 vanilla DQNs were fitted, not renamed copies or rules.
Same initial seed71 and train-seed pool10000..10063; standard observations have zero
risk channels, predictive observations contain trained model risks. Both have143 inputs,
64x64 ReLU hidden layers and34 Q outputs. CPU PyTorch2.9.1+cpu (cuda build=None),
two torch threads; learning rate .0005, batch64, gamma .98, buffer20k, starts256,
one gradient step per4 decisions, target update500, epsilon1→.05 over60% of training.

Four physical ticks/decision. Training-step counts exclude validation rollouts; wall
times include checkpointing/validation and occasional concurrent development work.
RSS is process memory, not GPU allocation or a process-isolated peak. CPU utilization
was not continuously sampled; thread budgets and throughput are measured/reported.

| Policy | RL decisions | Training physical ticks | Seconds | Decisions/s | Final RSS MiB | Chosen checkpoint decisions | Validation return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{training_table}

Actual model parameter changes, finite values, save/load and strategic action execution
were verified. A separate320-decision genuine smoke fit and40-decision resumed fit
passed automated assertions. Periodic best selection uses four seeds20000..20003;
12 final comparison seeds30000..30011 were reserved before tuning. A12k budget was
chosen as bounded exploratory CPU training, not an adequate-convergence guarantee.
No large search or uncontrolled training loop was used.

Reward, complete observation order, actions, invalid no-ops, termination/truncation and
mathematics are in AI_ARCHITECTURE.md and the expanded learning guide. The local action
executor retains safety/A*/water but does not repair bad learned allocations with the
traditional strategy. Fixed-size whole-map random draws preserve common exogenous
fire samples for equal ticks. Weather at40 and ignitions at80 are shared across modes.

## Preliminary held-out comparison
Each mode uses12 identical scenario seeds/resources/schedules, at most300 ticks.
Preservation is never-ignited forest fraction, not hectares. ± is episode sample SD.

| Controller | Episodes | Preservation % mean ± SD | Water mean | Fire-free success rate | Invalid mean | Net travel mean | Return mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{comparison_table}

{conclusion}

“Success” is fire-free termination below80% historical damage; natural fuel exhaustion
can also end fire. Preservation is therefore the primary outcome, not this success
flag alone. Net endpoint travel undercounts within-interval detours. Traditional
reassignment statistics are zero because no strategic RL commands are issued; do not
interpret that as measuring every internal target change. Latency fields distinguish
network-only prediction, observation/predictor preparation and traditional allocation.
Full episode-level quantities, containment times and latency are in experiments/controllers.json.

## Diagnosis and controlled investigations
Early standard validation checkpoints were passive or frequently invalid. At10k the
validation return improved; at12k it worsened, so latest was not selected. Prediction
also failed to produce stable strategic coordination. Likely causes: sparse delayed
damage prevention, many unavailable sector actions, one-vehicle command per interval,
lossy sector summaries, no masking, limited training/scenario budgets and incentive to
avoid some resource/invalid costs. We preserved the competent traditional baseline and
did not add a rule-based fallback disguised as learning.
Measured2/4/8-tick random-policy probes (experiments/interval_probe.json) examine speed,
responsiveness and invalid-action accumulation. Four remains an initial compromise;
random returns are not evidence of learned-controller superiority. Natural versus
weighted/calibrated supervised models were also tested. More training/reward/observation
experiments should use new validation and final-test reserves after inspecting these
final results. Do not tune on these12 test scenarios and call them untouched again.

## Continuation and artifacts
models/{{dqn,predictive}} contain best.zip/latest.zip, metadata.json,
best_selection.json, validation.json, episodes.jsonl, progress.jsonl, replay.pkl and RNG
audit states. Resume restores optimizer/weights/buffer/decision count, preserves validation
history and rejects incompatible mode/interval/schema. In-progress environment state is
not restored; episodes restart, so exact uninterrupted continuation is not claimed.
Existing fresh runs are protected; choose a new directory or --resume. Standard DQN
does not implement Double/Dueling variants, prioritized replay or arbitrary action masks.
Learning/validation curves are generated only from actual JSONL/JSON logs.
{commands}
''')
validation=f'''## Milestone 02 verification — 2026-12-05

Baseline before changes:45 tests passed in17.13s; recoverable source checkpoint
checkpoints/milestone01_before_milestone02.zip (52 files). Python3.12.16,15.68GiB RAM,
12 logical CPUs. Installed pinned CPU learning libraries in existing .venv and retained
NumPy/Panda3D versions. pip check reports no broken requirements; lock includes CPU index.

Final full suite: **{suite.attrib['tests']} passed, 0 failures/errors**, JUnit duration
{float(suite.attrib['time']):.3f}s. Command:
`.\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=output\\milestone02_tests.xml`.
All45 Milestone01 tests remain. Added meaningful checks for data determinism/seed groups,
counterfactual/RNG isolation, incomplete horizons/re-ignition labels, shared features,
prediction masking/cache/serialization/schema, both environment checkers, observations,
safe invalid actions, policy assignments, reward hacking, termination/truncation,
genuine neural updates/checkpoints/resume, finite Qs, both deployed controllers and
detached recorded and direct AI snapshots. Compileall and dependency checks executed.

Supervised fits and two12k-decision DQNs completed with real artifacts/metrics. Final
paired60-episode comparison completed; prediction artifacts were independently reloaded
and reevaluated. Headless predictive CLI completed40ticks with recording and no Panda3D.

Native1280x720 Intel Iris Xe graphical integration (heatmap, inspector, periodic steps):

| Mode | Frames | Mean FPS | p95 ms | Constructor startup s | RSS MiB before → after |
| --- | ---: | ---: | ---: | ---: | --- |
{graphics_table}

These short measurements include one simulation step each30 frames; normal interactive
rendering caps at60FPS. Constructor time excludes earlier Python/import startup.
H toggling, actual Q inspector, all four mode transitions, reset and historical-state
isolation are asserted in tools/ai_graphics_check.py. Native captures output/ai_*.png
were inspected; spatial plots include real false alarms/misses. Windows focus warnings
did not prevent rendering. Manual human pointer trials and hours-long soak remain
unverified. No real-world physical validation or operational-emergency claim.

Integration fixes: Windows c10.dll1114 after GL context resolved by importing CPU torch
before Panda initialization; cached GUI text avoids repeated layout; AI snapshots deep
copy nested data; decision-clock offset aligned between Gym/deployment; forecast invalidation
on weather/ignition; trained policy predictor digest checked; saved replay remains detached.
No meaningful assertion or original test was removed. Scientific findings remain negative
or inconclusive rather than reclassified as model success.
'''
old=(ROOT/'docs/VALIDATION_REPORT.md').read_text(encoding='utf-8').split('## Milestone 02 verification')[0]
(ROOT/'docs/VALIDATION_REPORT.md').write_text(old.rstrip()+'\n\n'+validation,encoding='utf-8')
write('MILESTONE_02_REPORT.md',f'''# AEGIS Milestone 02 report — 2026-12-05

## Executive status
Integrated implementation, actual supervised/DQN training and available verification are
complete. Empirical learned-policy quality remains limited: robust prediction-aware
allocation superiority is **not demonstrated**. Both learned controllers are genuine,
saved/reloadable and functional, but they underperform the traditional baseline in this
preliminary comparison. This is a research prototype, not real-world wildfire forecasting.

{conclusion}

## Architecture and delivery
Preserved Milestone01 NumPy/Panda3D simulation, operational engines, traditional baseline,
camera, scenarios/weather/ignitions, quality controls and detached replay. Added shared
34-feature extractor/schema; seed-group synthetic dataset and counterfactual labels;
genuine supervised models with held-out calibration; batch inference/cache;143-value
Gym observation,34 safe strategic actions, reward/termination; two independent CPU SB3
DQN fits with checkpoints/logs/resume; held-out controller evaluation and real plots.
Graphics adds four artifact-gated modes, batched terrain heatmap/legend/timestamp,
actual Q/action/reward/checkpoint inspector and historical forecasts/actions.

New modules: aegis/prediction/{{features,dataset,models,service}};
aegis/reinforcement/{{strategic,observation,reward,gym_env,training,deployment}};
aegis/evaluation/{{controllers,plots}}; visualization/ai_overlay.py; lab.py and evidence tools.
AGENTS/README/blueprint/technical/learning/development/validation documentation updated.
Dedicated dataset/prediction/training/architecture reports record schemas and limitations.
The learning guide adds30 substantial ML/RL chapters with equations/examples/defense Q&A.

## Dataset and supervised evidence
{rows:,} eligible-cell observations,86 terrain groups; schema {dataset['schema']}.
Five complete future ticks, no additional suppression, constant weather, independent
cloned rollouts; current suppression/fuel preserved. Current burning/burned/protected/
noncombustible cells excluded; incomplete horizons rejected. No scenario leakage.

| Partition | Scenarios | Terrain seeds | Rows | Positive | Negative | Prevalence |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
{part_table}

| Model | Val AP | Test AP | Precision | Recall | F1 | ROC-AUC | Brier | Batch ms | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{model_table}

Deploy {prediction['selected']}: best validation AP plus materially lower latency and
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
{training_table}

Validation selects best mean return on20000..20003, never final test. Actual parameter
updates/checkpoint loading/finite Q values verified. Full training logs/curves saved.
Aggregate CPU utilization was not continuously sampled; thread budget/RSS/throughput
are reported rather than invented. Timing includes validation and development contention.

## Preliminary final comparison
12 unseen scenarios each, identical resources/exogenous schedule/fire samples;60 episodes.

| Controller | Episodes | Preservation % ± SD | Water | Success | Invalid actions | Net travel | Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{comparison_table}

Inspect experiments/controllers.json for every episode, containment and measured latency.
Success is defined fire-free status, not proof of successful intervention; natural fuel
exhaustion can produce it. Preservation is primary. One training seed per policy and
wide paired uncertainty preclude a scientific superiority claim.

## Integration and tests
**{suite.attrib['tests']} tests passed**, zero failures/errors; all45 original tests kept.
Short genuine training/resume, both checkers, actual deployments and no-render imports
were verified. Compileall and pip check passed. Headless learned mode and recording ran.
Actual native Intel Iris Xe checks exercise heatmap, inspector, all modes/reset/replay:

| Mode | Frames | Mean FPS | p95 ms | Constructor startup s | RSS MiB before → after |
| --- | ---: | ---: | ---: | ---: | --- |
{graphics_table}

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
{commands}

## Milestone03 recommendation
Keep these12 final seeds as a published exploratory result, not a tuning target. Add
new validation/final reserves and multiple training seeds; investigate longer budgets,
observation/action availability encoding and principled reward/curriculum changes.
Measure exact travel/reassignment/CPU usage, interval sensitivity and high-risk calibration;
then perform controlled statistical comparisons and longer GUI/memory tests. Preserve
the competent traditional baseline and report negative results transparently.
''')
artifacts=[]
for folder in ('models','experiments','data'):
    for path in (ROOT/folder).rglob('*'):
        if path.is_file() and path.name!='artifact_manifest.json':artifacts.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,
                                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(ROOT/'experiments/artifact_manifest.json').write_text(json.dumps({'artifacts':artifacts},indent=2))
print('Wrote five evidence-based milestone reports and artifact manifest.')
