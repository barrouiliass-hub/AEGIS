"""Write final reports from completed, versioned evidence files."""
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT/'experiments/m03'
EVIDENCE = ROOT/'output/m03'
DOCS = ROOT/'docs'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, content):
    (DOCS/name).write_text(content.strip()+'\n',encoding='utf-8')


final=read(EXPERIMENT/'final_benchmark.json')
old=read(EXPERIMENT/'legacy_on_reserved.json')
historical=read(ROOT/'experiments/controllers.json')
predictor=read(ROOT/'models/prediction/evaluation.json')['models']['logistic']
deployment=read(ROOT/'models/m03/deployment.json')
tests=ET.parse(ROOT/'output/m03-final.xml').getroot().find('testsuite')
assert tests is not None and int(tests.attrib['failures'])==int(tests.attrib['errors'])==0
native={q:read(EVIDENCE/f'graphics-{q}.json') for q in ('low','medium','high')}
assert all(row['native'] for row in native.values())
headless=read(EVIDENCE/'headless.json')
launcher=read(EVIDENCE/'launcher.json')
trains=[]
for path in sorted((EXPERIMENT/'final').glob('*/training.json')):
    row=read(path)
    row['run']=path.parent.name
    row['selected']=read(path.with_name('selection.json'))['decisions']
    trains.append(row)
assert len(trains)==6 and all(row['parameters_changed'] and row['cuda_build'] is None for row in trains)
decisions=sum(row['new_decisions'] for row in trains)
ticks=sum(row['physical_ticks'] for row in trains)
pair=final['paired_predictive_minus_standard']
lo,hi=[100*x for x in pair['interval_95']]
summary=final['summary']
best_result=', '.join(f'{mode} {100*summary[mode]["preservation"]["mean"]:.2f}%' for mode in ('standard','predictive','traditional'))
conclusion=f'''On the same 32 reserved terrains, {best_result}. The paired predictive-minus-standard
difference was **{100*pair['mean']:+.2f} percentage points** (95% crossed-bootstrap interval
**[{lo:+.2f}, {hi:+.2f}]**). Evidence for a preservation benefit from the forecast remains
inconclusive. Both learned variants achieved greater mean preservation than feasible random
allocation on this sample and issued zero invalid commands. The traditional dispatcher
preserved more forest than either learned policy. Predictive PPO wetted more cells and
extinguished fewer cells than standard PPO on average.'''
comparison='\n'.join(f"| {mode} | {r['terrains']} | {r['episodes']} | {r['preservation']['mean']*100:.2f} ± {r['preservation']['terrain_sd']*100:.2f} | {r['water']['mean']:.2f} | {r['suppression']['mean']:.2f} | {r['wetting']['mean']:.2f} | {r['invalid']['mean']:.2f} | {r['travel']['mean']:.2f} |" for mode,r in summary.items())
additional='\n'.join(f"| {mode} | {r['fuel_loss']['mean']:.2f} | {r['active_ticks']['mean']:.1f} | {r['assignments']['mean']:.2f} | {r['reassignments']['mean']:.2f} | {r['return_total']['mean']:.2f} | {r['inference_median_ms']['median']:.3f} |" for mode,r in summary.items())
outcomes='\n'.join(f"| {mode} | {r['outcomes'].get('low-damage containment',0)} | {r['outcomes'].get('fire terminated',0)} | {r['outcomes'].get('severe destruction',0)} | {r['outcomes'].get('timeout',0)} |" for mode,r in summary.items())
legacy='\n'.join(f"| {mode} | {r['preservation']*100:.2f} | {r['water']:.2f} | {r['invalid']:.2f} | {r['travel']:.2f} |" for mode,r in [('M02 standard DQN',old['summary']['dqn']),('M02 predictive DQN',old['summary']['predictive']),('M03 standard PPO',{k:summary['standard'][k]['mean'] for k in ['preservation','water','invalid','travel']}),('M03 predictive PPO',{k:summary['predictive'][k]['mean'] for k in ['preservation','water','invalid','travel']})])
# Legacy runtime summaries store scalars, unlike the final grouped table.
train_table='\n'.join(f"| {r['run']} | {r['decisions']:,} | {r['physical_ticks']:,} | {r['seconds']:.1f} | {r['decisions_per_second']:.1f} | {r['cpu_seconds']:.1f} | {r['rss_mib']:.1f} | {r['selected']:,} | {r['best_score']*100:.2f}% |" for r in trains)
graphics_table='\n'.join(f"| {q} | {r['frames']:,} | {r['active_sample_ticks']} | {r['fps']:.2f} | {r['p50_frame_ms']:.2f} | {r['p95_frame_ms']:.2f} | {r['p99_frame_ms']:.2f} | {r['startup_seconds']:.2f} | {min(r['process_rss_mib']):.1f}–{max(r['process_rss_mib']):.1f} |" for q,r in native.items())
headless_table='\n'.join(f"| {mode} | {r['ticks']} | {r['ticks_per_second']:.1f} | {r['startup_seconds']:.3f} | {r['rss_mib']:.1f} |" for mode,r in headless.items())
candidate_rows=[]
for kind in ('dqn-flat','ppo-flat','ppo-staged'):
    logging=read(EXPERIMENT/'candidates'/kind/'validation.json')
    candidate_rows.append(f"| {kind} | {' | '.join(f'{r['score']*100:.2f}%' for r in logging)} | {statistics.mean(e['invalid'] for e in max(logging,key=lambda row:row['score'])['episodes']):.2f} |")
candidate_table='\n'.join(candidate_rows)
route='\n'.join(f"| {mode} | {statistics.median(cost):.2f} | {100*sum(c>5 for c in cost)/len(cost):.1f}% |" for mode in ('random_feasible','standard','predictive')
                for cost in [[r['mean_route_cost'] for r in final['episodes'] if r['strategy']==mode and r['mean_route_cost'] is not None]])

write('FINAL_BENCHMARK_REPORT.md',f'''# Final benchmark report

{conclusion}

## Experimental design

Training terrains are 41000–41127. Candidate validation used 42000–42007 and final
checkpoint selection used 42000–42011. Final terrains 43000–43031 were reserved before
tuning. Each learned variant has independent training seeds 71, 137 and 211 with the
same budget, observation processing, masking, reward and curriculum. The only model
input difference is the forecast features. The best checkpoint for each run was
selected by mean validation preservation. The GUI checkpoint for each variant was
also selected on validation before opening the final reserve.

The final experiment ran **{len(final['episodes'])} episodes**: 32 for each of four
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
{comparison}

| Strategy | Fuel lost | Fire-active ticks | Accepted assignments | Reassignments | Mean mission return | Median model-call ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{additional}

Travel counts actual successful waypoints. The assignment fields are strategic-command
counts. The original traditional algorithm dispatches inside its operational loop, so
its internal assignment counts are outside that instrument. The traditional model-call
column times the nominal comparison action selection and does not measure its internal
greedy allocation. Comparisons include actual module and prepared-policy times separately
in the validation report. The full episode records contain means, medians, outcome counts,
per-action frequencies, reward components and containment ticks for qualifying episodes.

| Strategy | Low-damage containment | Higher-damage fire termination | Severe destruction | Timeout |
| --- | ---: | ---: | ---: | ---: |
{outcomes}

Containment means fire-free after the scheduled ignition window with ≤10% historical
damage. It can occur naturally. Effective vehicle suppression and preventive wetting
are separate counts. Physical quantities remain in simulation units. The primary metric
is undamaged share of the initially combustible forest.

## Paired uncertainty

We resampled paired training-seed rows and terrain columns 6,000 times. This preserves
common terrain conditions and model-seed pairing. The per-training-seed mean differences
were {', '.join(f'{100*x:+.2f} pp' for x in pair['seed_means'])}. Scenario-level SD of the
seed-averaged paired differences was {100*pair['scenario_sd']:.2f} pp, and the standardized
paired effect was {pair['paired_standardized_effect']:+.3f}. Three independent training seeds
still limit the precision of this interval. Traditional led both learned policies in this
synthetic study. Full paired intervals against traditional are in `final_benchmark.json`.

## Historical checkpoints on the same reserve

The original two single-seed checkpoints were assessed separately after final selection,
using their original 34-command semantics and current shared vehicle safety instrumentation.
This comparison supports operational conclusions. It cannot isolate the effects of the
algorithm, action schema, shaping, curriculum and budget because those changed together.

| Policy | Preserved % | Water units | Invalid | Actual travel |
| --- | ---: | ---: | ---: | ---: |
{legacy}

An older 12-terrain experiment used a different test pool and a different travel metric.
Preservation there was {100*historical['summary']['dqn']['preservation']['mean']:.2f}% for
standard DQN and {100*historical['summary']['predictive']['preservation']['mean']:.2f}% for
predictive DQN. Those percentages are historical and should be interpreted separately.

## Forecast scope and suggested interpretation

The unchanged five-tick Logistic Regression predictor had held-out AP {predictor['test']['average_precision']:.4f},
F1 {predictor['test']['f1']:.4f}, Brier {predictor['test']['brier']:.6f} and ROC-AUC
{predictor['test']['roc_auc']:.4f}. It uses its original fitted probabilities.
Candidate observations include current target costs and local forecast context. Longer
routes are one plausible reason a five-tick lead may be insufficient. The measured
weighted route cost uses distance and slope, so it is a proxy for travel time.

| Strategy | Median of episode mean route cost | Episodes with mean cost >5, among accepted target episodes |
| --- | ---: | ---: |
{route}

A longer forecast horizon was not fitted or tested. We kept this predictor fixed to
preserve the standard-versus-predictive comparison. Future experiments could improve
credit assignment and test longer usable lead times against a new reserve. The observed
effect applies to the simulation, resource assumptions, and training budget here.

Plots and episode records are in `experiments/m03/index.html` and `experiments/m03/plots/`.
''')

write('FINAL_VALIDATION_REPORT.md',fr'''# Final validation report

## Executed and passed

- Baseline pytest before changes had 61 passes. Full final pytest had **{tests.attrib['tests']} passes**, zero failures/errors,
  in {float(tests.attrib['time']):.2f} s as recorded in `output/m03-final.xml`.
- Both Gymnasium and SB3 checkers ran. Tests exercised real PPO optimizer updates,
  reload, zero probabilities on masked actions, digest rejection, reward, partitions,
  reproducible presets, benchmark parsing, and all prior tests.
- `pip check` and `compileall` passed. The Windows launcher executed a {launcher['steps']}-tick
  headless predictive mission and recorded {launcher['metrics']['preventive_wetting']} actual preventive wetting.
- Native 1280×720 windows verified the heatmap, true policy probabilities, projected terrain
  picking, ignition callback, repeated resets, synchronized comparisons, presentation layout,
  actual water discharge, benchmark display, and historical isolation. The older 40-tick
  Milestone 02 recording was also loaded and inspected through its Q-value view.

## Measured graphics and stability

| Quality | Frames | Timed sim ticks | FPS | p50 frame ms | p95 ms | p99 ms | Startup s | Sampled RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{graphics_table}

Renderer is {native['medium']['renderer']}. Frame timings include a real simulation tick
every 30 frames, periodic weather changes, active forecasts, and visible effects and
inspector. Medium trial ran {native['medium']['measured_seconds']:.1f} seconds without monotonic
growth in sampled working memory. It did show frame-time spikes during tick updates.
The native figures are specific to this workload. Milestone 02's roughly 44 FPS arose
from a different workload. Process RSS is sampled and excludes graphics allocations.
Media are real frame captures in `output/m03`, including the prior application capture.

| Headless controller | Ticks | Ticks/s | Environment startup s | RSS MiB |
| --- | ---: | ---: | ---: | ---: |
{headless_table}

Headless predictive deployment included a median prepared policy time of
{headless['predictive_v3']['prepared_policy_p50_ms']:.2f} ms and separately timed batched
feature extraction/inference of {headless['predictive_v3']['prediction_p50_ms']:.2f} ms across
{headless['predictive_v3']['uncached_prediction_batches']} uncached snapshots.
The inference preparation includes reachability and observation, whereas the network-only
comparison is in the benchmark report. Existing predictor model-only batch median was
{predictor['batch_1600_ms']:.3f} ms on 1,600 rows.

## Executed failures and corrections

- Initial training probes could not write NumPy terminal observations added by SB3. Training
  now records scalar/JSON-native transition evidence. The three candidates were rerun.
- Initial wetting test targeted a cell outside the source's one-tick neighborhood. The
  corrected test validates pre/post modeled hazard for an adjacent cell.
- An offscreen startup failed to load Windows' font because the returned path had incorrect
  case for Panda3D's file resolver. Canonicalization and a fallback handle both cases.
- Visual review flagged vertically cropped presentation/compare views. The viewport now
  derives horizontal FOV from its aspect while retaining vertical FOV. The benchmark
  backdrop now covers the controls that it replaces. Geometry updates reuse vertex formats,
  preallocate rows and compute scalar terrain heights without allocating arrays.
- Windows emitted a focus warning in the sandbox. Captures and engine checks completed.

## Unverified and environmental limits

Human mouse usability, an hours-long soak, alternate operating systems and other graphics
hardware were not verified. Short frame tests do not establish lifetime memory stability.
Results concern a synthetic model with uncalibrated weather and fuel. A longer prediction
horizon and independent real-world validation are outside the executed experiments.

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\m03-final.xml
.\.venv\Scripts\python.exe -m compileall -q aegis tools main.py lab.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality medium --frames 3600 --captures
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality low --frames 900
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality high --frames 900
.\.venv\Scripts\python.exe tools\m03_runtime.py
.\.venv\Scripts\python.exe tools\m03_runtime.py --legacy
```
''')

write('MILESTONE_03_REPORT.md',f'''# Milestone 03 delivery report

Selected **Maskable PPO** for both final learned controllers. Built a shared route-backed
action space, preventive wetting and a more informative observation. Trained six independent
CPU checkpoints with **{decisions:,} total decisions** and **{ticks:,} physical training ticks**.

{conclusion}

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
{candidate_table}

## Final training

| Run | Decisions | Physical ticks | Wall s | Decisions/s | Process CPU s | End RSS MiB | Selected decision | Validation preservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{train_table}

The 25,088-decision budget per seed covered 49 PPO rollouts. Six concurrent CPU runs
had bounded memory, and no model imported Panda3D during training. Wall times include
validation and concurrent workload. Checkpoint metadata freeze all selections before
the final-terrains evaluation. Deployment chooses {deployment['standard_v3']['checkpoint']}
and {deployment['predictive_v3']['checkpoint']} on validation. The file map and README
give commands for new experiments and resume. Saving the optimizer and weights does
not reproduce an interrupted episode exactly.

## Visual and technical delivery

The renderer keeps Panda3D and uses procedurally shaded relief, varied vegetation,
river/road materials, a soil cross section, labelled vehicles, pooled fire/smoke and
actual discharge traces. The dashboard has presentation mode, synchronized live
comparison, sector/path toggles, seven evidence plots and two benchmark views. Risk
overlays show an actual timestamp, probability scale and optional opacity. The inspector
shows real PPO probabilities and critic estimates. It reads historical DQN recordings too.

Final pytest passed **{tests.attrib['tests']} tests**. Native low/medium/high averaged
{native['low']['fps']:.1f}/{native['medium']['fps']:.1f}/{native['high']['fps']:.1f} FPS.
The medium test ran {native['medium']['frames']:,} frames with real model updates. See
FINAL_VALIDATION_REPORT for startup, RSS, latency, frame-time spikes and unverified work.
FINAL_BENCHMARK_REPORT includes the same-reserve comparison to the original policies,
precise intervals, actual distance, and resources. The final data do not establish a
predictive preservation advantage. Avoid retuning against the now-inspected final reserve.
''')

write('FINAL_PROJECT_REPORT.md',fr'''# AEGIS final project report

AEGIS studies whether short-horizon wildfire risk helps reinforcement learning coordinate
three firefighting engines. It runs locally on CPU and renders a simulated 3D relief map
on Intel Iris Xe. Its evidence is restricted to an experimental synthetic wildfire system.

## Scientific result

{conclusion}

There are two distinct successes: the learning stack trained and deployed the checkpoint
variants, and routing constraints eliminated invalid commands across the reserved episodes.
Neither result establishes improved preservation from adding predictive information.

## Architecture and data flow

The `Environment` owns independent terrain and fire RNG streams, authoritative grid arrays,
and all physical transitions. Burning neighbors contribute bounded probabilities derived
from wind, elevation, moisture and fuel. Agents update water, routes or targets before
the full grid ignition draw. Terrain and agents remain independent of Panda3D. The UI
reads detached historical or live snapshots. It renders one landscape in the interactive
paired comparison to preserve frame time.

Supervised training used 841,569 eligible cell observations grouped across 86 terrains.
Independent five-tick counterfactual branches disable further suppression and assume
constant weather. They preserve previous intervention state. Training and inference use
the same 34 current-state features and terrain-split partitions. Logistic Regression
was selected by validation AP and latency and retained its original fitted probabilities.
It has held-out AP {predictor['test']['average_precision']:.4f}, Brier {predictor['test']['brier']:.6f},
and is the frozen predictor for both the risk overlay and predictive observation.

Both final policies use 384 normalized inputs and a shared 61-command executor. They
can dispatch a vehicle to suppress an active target, send it to wet a threatened healthy
cell, release it from an assignment, request refill or maintain allocations. A routed
stage and operational safety are evaluated against current state. The standard model
gets zero forecast fields. Maskable PPO samples from feasible options in training and
uses the mode of the same masked actor distribution at deployment. The critic and actor
run locally, and the inspector records the actual probability distribution and critic
estimate rather than generating explanations.

The base reward in `mission_reward` is
`−100ΔD/F −5ΔL/F −.0001ΔW −.0001T −.08I −.003A +5(1−D_end/F)E`.
Here `ΔD` is newly historically damaged forest, `ΔL` is fuel lost, `F` initial forest
cells, `ΔW` water use, `T` traveled grid steps, `I` invalid command, `A` assignment
replacement and `E` an episode-end indicator. It adds the shared threat potential
`γΦ(s′)−Φ(s)` with `Φ=−20Σp_i/F` using physical one-step hazards and zero terminal
potential. If the potential improves from −.4 to −.2, this contributes .202 at γ=.99.
Water and movement remain costs, and the scheme has no positive allowance per
extinguishment. See the learning guide for the derivation and examples.

## Execution and deliverables

Open `RUN_AEGIS.bat`, or run the following from the project root.

```powershell
.\.venv\Scripts\python.exe main.py --mode predictive_v3 --preset multiple --presentation
.\.venv\Scripts\python.exe -m pytest -q
```

Read the README for the exact training and reserved benchmark reproduction commands.
The project archive at `output/AEGIS_submission.zip` carries application source, pins,
the saved deployment models, original reference checkpoints, final evidence, reports
and launchers. Set up the local `.venv` from the lock file on a new machine. Large
regenerable sample data and replay buffers are excluded from the archive and retained
in the workspace. `PROJECT_DEFENSE_GUIDE.md` includes 48 questions and a presentation
explanation. `DEMO_SCRIPT.md` walks through a live mission and the experimental results.

## Limits and future experiments

The simulator's processes are simplified and uncalibrated, and its forecast horizon is
only five ticks. The short research budget and three training seeds limit generalization.
Candidate ranking within sectors is rule-based, and strategic action aggregation loses
fine spatial detail. A single benchmark comparison cannot establish real operational
benefit. Longer training, alternative prediction horizons, physical calibration and
additional independent final reserves are reasonable next experiments.

Engineering references: [Maskable PPO implementation](https://sb3-contrib.readthedocs.io/en/v2.7.1/modules/ppo_mask.html),
[invalid-action masking study](https://arxiv.org/abs/2006.14171), and
[SciPy shortest paths](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.dijkstra.html).
''')

print('Wrote four final reports from measured artifacts.')
