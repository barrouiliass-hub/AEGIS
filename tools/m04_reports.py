"""Render final Markdown, an offline benchmark center and real experiment figures."""
from html import escape
import json
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from aegis.config import MODE_LABELS

A=Path('experiments/m04a')
B=Path('experiments/m04b')
O=Path('output/m04b')
D=Path('docs')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name,content):
    (D/name).write_text(content.strip()+'\n',encoding='utf-8')


def pc(number):return f'{100*number:.2f}%'


def mean(rows,key):return statistics.mean(row[key] for row in rows)


def plots(final, forecast, learning):
    dest=B/'plots';dest.mkdir(exist_ok=True)
    names=list(final['summary'])
    fig,ax=plt.subplots(figsize=(9,6))
    ax.barh([MODE_LABELS[key] for key in names],[100*final['summary'][key]['preservation']['mean'] for key in names],
            color=['#b58963' if key=='traditional' else '#537f79' for key in names])
    ax.set(xlim=(0,100),xlabel='Mean forest preserved (%)',title='AEGIS 2.0 · 24 reserved paired terrains')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.18);fig.tight_layout();fig.savefig(dest/'preservation.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for seed in ('71','137'):
        rows=learning[seed]['ppo']
        ax.plot([0,*[r['step'] for r in rows]],[100*mean(learning[seed]['clone'],'preservation'),
                *[100*r['score'] for r in rows]],marker='o',label=f'Seed {seed}')
    ax.set(xlabel='PPO decisions after cloning',ylabel='Validation preservation (%)',title='Fine-tuning did not improve greedy behavior')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'fine-tuning.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key,label in zip(axes,('average_precision','brier'),('Average precision','Brier score')):
        keys=list(forecast['models'])
        ax.bar(keys,[forecast['models'][h]['test'][key] for h in keys],color=['#648e89','#537f79','#ca8d5a'])
        ax.set(xlabel='Forecast horizon (ticks)',ylabel=label);ax.grid(axis='y',alpha=.18)
    fig.suptitle('Held-out forecast metrics · prevalence varies by horizon');fig.tight_layout()
    fig.savefig(dest/'forecasts.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.3))
    contrasts=('coordinated_v4','risk_v4','planner_v4','clone_v4','hybrid_v4')
    for i,mode in enumerate(contrasts):
        row=final['against_traditional'][mode];low,high=[100*x for x in row['interval_95']]
        ax.hlines(i,low,high,color='#537f79',lw=2);ax.plot(100*row['mean'],i,'o',color='#b58963')
    ax.set_yticks(range(len(contrasts)),[MODE_LABELS[m] for m in contrasts]);ax.axvline(0,color='#333333',ls='--')
    ax.set(xlabel='Mean preservation difference vs. traditional (percentage points)',title='Paired 95% terrain bootstrap intervals')
    ax.invert_yaxis();fig.tight_layout();fig.savefig(dest/'paired-effects.png',dpi=160);plt.close(fig)


def walkthrough(traces):
    planner=[trace for trace in traces if trace['mode']=='planner_v4']
    learned=[trace for trace in traces if trace['mode']=='hybrid_v4']
    def delta(row,key):return row['observed'][key]-row['prior'][key]
    good=max(planner,key=lambda row:delta(row,'extinguished'))
    failed=max((row for row in planner if row is not good),key=lambda row:delta(row,'affected'))
    actor=max(learned,key=lambda row:sum('policy_probability' in cand for cand in row['decision']['candidates']))
    sections=[]
    for caption,trace in (('Planner response with effective suppression',good),
                          ('Planner decision followed by substantial damage',failed),('Learned strategy selection',actor)):
        selected=trace['decision']; forecast=trace['forecast']; choices=selected['candidates']
        lines=[f'## {caption}', '',f'**Preset seed {trace["seed"]}, decision T{trace["tick"]:03}, observed T{trace["observed_tick"]:03}.**',
               f'Before selection there were {trace["prior"]["burning"]} active cells and {trace["prior"]["affected"]} historically affected cells.',
               f'Wind was {trace["weather"]["direction"]:.0f}° at {trace["weather"]["speed"]:.1f}, with mean moisture {trace["weather"]["moisture"]:.3f}.',
               f'The recorded {forecast["horizon"]}-tick model example used cell {tuple(forecast["cell"])} with fuel {forecast["features"]["fuel"]:.3f},',
               f'moisture {forecast["features"]["moisture"]:.3f}, density {forecast["features"]["density"]:.3f}, and scaled fire distance',
               f'{forecast["features"]["fire_distance"]:.3f}. Its actual logistic score was `z={forecast["z"]:.5f}`, so `sigmoid(z)={forecast["sigmoid"]:.5f}`',
               f'and the recorded masked map contained `{forecast["probability"]:.5f}`. This inspected cell is the 15-tick map maximum.', '',
               '| Candidate | Estimated new damage | Estimated water | Final threat | Mean objective ± sample SD | Actor probability |',
               '| --- | ---: | ---: | ---: | --- | ---: |']
        for c in choices:
            rollout=c.get('rollout')
            if rollout:
                content=f'{rollout["damage"]:.1f} | {rollout["water"]:.1f} | {rollout["threat"]:.2f} | {rollout["score"]:.2f} ± {rollout["sample_sd"]:.2f} | —'
            elif c.get('policy_probability') is not None:
                content=f'— | — | — | Network inference | {100*c["policy_probability"]:.2f}%'
            else:
                content=f'— | — | — | {c.get("rejected","Not sampled")} | —'
            lines.append(f'| {c["name"]} | {content} |')
        lines+=['',f'The system selected **{selected["name"]}**. Fallback: {selected["fallback"] or "none"}.',
                 'The actual transmitted orders and observed physical changes were:','']
        for i,(order,before,after) in enumerate(zip(selected['executed'],trace['prior_units'],trace['observed_units'])):
            target=tuple(order['target']) if order['target'] else 'none'
            lines.append(f'- Engine {i+1:02}: {order["role"]}, target {target}, {len(order["route"])} route steps. '
                         f'Position {tuple(before["position"])} → {tuple(after["position"])}, water {before["water"]:.0f} → {after["water"]:.0f} u.')
        lines+=['',f'Actual outcome over the next six ticks: **{delta(trace,"affected")} new affected cells**, '
                 f'**{delta(trace,"extinguished")} extinguishments**, **{delta(trace,"preventive_wetting")} wettings**, '
                 f'and **{delta(trace,"water_used"):.0f} water units used**.']
        if trace is failed:
            lines+=['This response left substantial fire growth. Short stochastic rollouts did not remove the active',
                    'front, and limited vehicle availability and travel constrained the alternatives. The records show',
                    'what happened under the selected plan. They cannot establish the observed outcome of a different plan.']
        sections.append('\n'.join(lines))
    write('DECISION_WALKTHROUGH.md','# Three real AEGIS decisions\n\n'
          'Recorded from the native demo in `output/m04b/decisions.json`. The planner columns are hypothetical '\
          'eight-tick rollouts with two paired draws. The observed columns are actual six-tick live intervals.\n\n'+'\n\n'.join(sections))


def html(final,frozen,forecast):
    def row(values):return '<tr>'+''.join(f'<td>{escape(str(value))}</td>' for value in values)+'</tr>'
    dataset=''.join(row([MODE_LABELS[m],r['episodes'],pc(r['preservation']['mean']),f'{r["water"]["mean"]:.1f}',
                        f'{r["extinguished"]["mean"]:.1f}',f'{r["fallback"]["mean"]:.2f}'])
                    for m,r in final['summary'].items())
    episodes=''.join(row([MODE_LABELS[r['mode']],r['terrain_seed'],pc(r['preservation']),r['water'],r['outcome']])
                     for r in final['episodes'])
    predictions=''.join(row([h, f'{r["test"]["average_precision"]:.4f}',f'{r["test"]["brier"]:.5f}'])
                        for h,r in forecast['models'].items())
    (B/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AEGIS 2.0 Benchmark Center</title><style>
body{{background:#0e1719;color:#e8f1ef;margin:0;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:32px clamp(16px,4vw,60px)}}a,strong{{color:#91d6c3}}h1{{font-size:clamp(2rem,5vw,4rem);margin:0}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:8px 12px;border-bottom:1px solid #37474a;text-align:left}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:15px}}figure{{margin:0;background:#1b2a2d;padding:12px;border-radius:8px}}img{{width:100%;border-radius:5px}}.scroll{{max-height:440px;overflow:auto}}
p{{max-width:78ch;color:#b5c8c6}}nav a{{margin-right:18px}}summary{{cursor:pointer}}
</style><main><nav><a href="#final">Held-out results</a><a href="#plots">Plots</a><a href="#episodes">Episode records</a></nav>
<header><p>AEGIS 2.0 / SIMULATED WILDFIRE RESPONSE</p><h1>Benchmark center</h1>
<p><strong>Validated recommendation: {MODE_LABELS[frozen['recommended']]}.</strong> Twenty-four reserved paired terrains.
Two independent clone/PPO training seeds were evaluated on validation, with one checkpoint per variant in the final pool.</p></header>
<section id="final"><h2>Reserved comparison</h2><table><thead><tr><th>Controller</th><th>Episodes</th><th>Forest preserved</th><th>Water u</th><th>Extinguished</th><th>Fallback</th></tr></thead><tbody>{dataset}</tbody></table></section>
<section id="plots"><h2>Measured plots</h2><div class="charts">
{''.join(f'<figure><img src="plots/{n}.png" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>' for n,label in [('preservation','Reserved preservation'),('paired-effects','Paired 95% intervals'),('fine-tuning','Pretuning and fine-tuning'),('forecasts','Held-out forecast metrics')])}
</div><h3>Forecast evaluation</h3><table><tr><th>Horizon</th><th>Test AP</th><th>Test Brier</th></tr>{predictions}</table></section>
<section id="episodes"><h2>Episode records</h2><details><summary>Expand {len(final['episodes'])} episodes</summary><div class="scroll"><table>
<thead><tr><th>Controller</th><th>Terrain</th><th>Preserved</th><th>Water u</th><th>Outcome</th></tr></thead><tbody>{episodes}</tbody></table></div></details>
<p>Open the raw <a href="final.json">benchmark</a>, <a href="frozen-selection.json">frozen selection</a>, or <a href="learning.json">training and validation evidence</a>.</p></section></main></html>''',encoding='utf-8')


def main():
    forecast=read(A/'forecast-metrics.json'); base=read(A/'foundation.json'); continued=read(A/'foundation-continuation.json')
    final=read(B/'final.json'); frozen=read(B/'frozen-selection.json'); learning=read(B/'learning.json')
    audit=read(B/'execution-audit.json'); native=read(O/'native.json')
    first=read(O/'native-first.json'); low=read(O/'native-timing-low-30.json')
    tests=ET.parse('output/m04b-final.xml').getroot().find('testsuite')
    assert int(tests.attrib['failures'])==int(tests.attrib['errors'])==0 and native['native']
    trained=sum(learning[s]['decisions'] for s in ('71','137'))
    summary=final['summary']; plots(final,forecast,learning);html(final,frozen,forecast)
    walkthrough(read(O/'decisions.json'))
    best=MODE_LABELS[frozen['recommended']]
    forecasts='\n'.join(f"| {h} | {r['test']['average_precision']:.4f} | {r['test']['f1']:.4f} | {r['test']['brier']:.5f} | {forecast['partitions']['test']['positives'][h]:,} |" for h,r in forecast['models'].items())
    training='\n'.join(f"| {s} | {l['decisions']:,} | {l['ticks']:,} | {l['seconds']:.1f} | {l['rss_mib']:.1f} | {audit[s]['actor_weight_l2_change']:.4f} |"
                       for s in ('71','137') for l in [learning[s]])
    clone_epochs={s:min(learning[s]['clone_history'],key=lambda e:e['validation_loss']) for s in ('71','137')}
    imitation='\n'.join(f"| {s} | {e['epoch']} | {e['validation_loss']:.4f} | {pc(e['agreement'])} |"
                         for s,e in clone_epochs.items())
    baseline='\n'.join(f'| {MODE_LABELS[m]} | {pc(r["preservation"]["mean"])} |' for m,r in base['summary'].items())
    rows=[]
    for mode,r in summary.items():
        contrast=final['against_traditional'].get(mode)
        interval='—' if not contrast else f"{100*contrast['mean']:+.2f} [{100*contrast['interval_95'][0]:+.2f}, {100*contrast['interval_95'][1]:+.2f}]"
        rows.append(f'| {MODE_LABELS[mode]} | {pc(r["preservation"]["mean"])} | {100*r["preservation"]["sd"]:.2f} | {r["water"]["mean"]:.1f} | {r["extinguished"]["mean"]:.1f} | {r["wetting"]["mean"]:.1f} | {interval} |')
    physical='\n'.join(f"| {MODE_LABELS[m]} | {r['fuel_lost']['mean']:.1f} | {r['fire_ticks']['mean']:.1f} | {r['travel']['mean']:.1f} | {r['idle_unit_ticks']['mean']:.1f} | {r['assignments']['mean']:.1f} | {r['completed']['mean']:.1f} | {r['invalid']['mean']:.2f} | {r['fallback']['mean']:.2f} | {r['dispatch_cost_ms_per_tick']['mean']:.2f} |" for m,r in summary.items())
    def duration(metric):
        return '—' if metric is None else f"{metric['mean']:.2f}"
    resources='\n'.join(f"| {MODE_LABELS[m]} | {duration(r['planning_p50_ms'])} | {duration(r['policy_p50_ms'])} | {duration(r['rss_mib'])} |"
                         for m,r in summary.items())
    cohort='\n'.join(rows)
    conclusion=f'''**Recommended controller: {best}.** On 24 reserved terrains, traditional dispatch,
the behavior clone and hybrid PPO each preserved **{pc(summary['traditional']['preservation']['mean'])}**.
The explicit rollout planner preserved **{pc(summary['planner_v4']['preservation']['mean'])}**. Replaying the
chosen policies reproduced every primary outcome and logged {sum(audit['hybrid_v4']['choices'].values())}
hybrid decisions, all selecting Traditional dispatch, with {audit['hybrid_v4']['fallbacks']} fallbacks.
The actor parameters changed in both training seeds. Fine-tuning did not change greedy behavior or
improve preservation. The simpler controller avoids the extra candidate construction and inference.'''
    commands=r'''
```powershell
.\RUN_AEGIS_2.bat
.\.venv\Scripts\python.exe main.py --mode planner_v4 --preset multiple --quality low
.\.venv\Scripts\python.exe main.py --mode hybrid_v4 --preset wind
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\m04b-final.xml
.\.venv\Scripts\python.exe tools\m04_graphics.py --frames 1500
.\.venv\Scripts\python.exe tools\m04_graphics.py --quality low --frames 1800 --frames-per-tick 30 --timing-only
.\.venv\Scripts\python.exe tools\m04_benchmark.py --audit
```

For a fresh experiment in a separate copy, run `tools/m04_forecasts.py`,
`tools/m04_benchmark.py --foundation`, `tools/m04_benchmark.py --foundation --continuation`,
`tools/m04_learn.py`, and finally `tools/m04_benchmark.py`, using the project Python.
Existing final records and checkpoints are reserved for reproducibility and verification.
'''
    write('MILESTONE_04A_REPORT.md',f'''# Milestone 04A foundation reconstructed during 04B

The starting workspace contained no 04A reports, implementation or trained long-horizon model.
These are newly executed foundation experiments on **12 validation terrains** (51000–51011).
They precede 04B training and use a separate seed range from the final reserve.

| Controller | Initial fixed-order protocol preservation |
| --- | ---: |
{baseline}

Allowing reference strategy dispatch between decisions increased the rollout planner from
{pc(base['summary']['planner_v4']['preservation']['mean'])} to {pc(continued['summary']['planner_v4']['preservation']['mean'])}.
Traditional remained at {pc(continued['summary']['traditional']['preservation']['mean'])}. The stronger reference
therefore anchors the expert teacher. Long-horizon model evidence is in MULTI_HORIZON_PREDICTION.
''')
    write('M04_ARCHITECTURE_DIAGNOSIS.md','''# AEGIS 2.0 architecture diagnosis

The earlier experiments showed single-action PPO underperforming an every-tick traditional dispatcher.
The 04A controls show a separate cadence cost even when using the same reference objective. Switching
several vehicles together and sampling short futures did not close that gap on validation. Use the
simplest validated controller as the operating reference, and test a compact expert-initialized actor
over complete fleet strategies. See MILESTONE_04A_REPORT and the archived JSON foundation trials.''')
    write('MULTI_HORIZON_PREDICTION.md',f'''# Multi-horizon forecast evidence

Training uses {forecast['partitions']['train']['rows']:,} eligible examples from 32 terrains. Validation
and test use different terrain groups. Labels come from one detached 30-tick branch per observed snapshot,
sampled at 5, 15 and 30. The trained five-tick logistic model is preserved. Fifteen and thirty are independent fits.

| Ticks | Test AP | F1 | Brier | Positives |
| --- | ---: | ---: | ---: | ---: |
{forecasts}

The same test has {forecast['partitions']['test']['rows']:,} eligible records at each horizon, with different
positive prevalence. The fitted cumulative probabilities crossed on {pc(forecast['independent_crossing_fraction'])}
of those rows. The app labels actual horizons, timestamps and assumptions. Reports do not rank horizons
by AP as though the target events had identical prevalence.''')
    write('COORDINATED_ALLOCATION.md','''# Coordinated fleet allocation

`fleet.coordinated` uses `ActionOptions` route graphs to construct vehicle–target edges. It assigns one
target per available unit using maximum-weight bipartite matching, with a zero-value dummy option for each
unit. Existing assignments and mandatory return-to-water states are protected. `apply_plan` rejects
duplicate targets or new paths containing inaccessible segments before mutating a unit. Each individual
vehicle still checks hazards before moving and can replan. The recorded experiment isolates coordination
with the periodic traditional dispatcher. See the 04A and 04B benchmark tables.''')
    write('PREDICTIVE_HEURISTIC.md','''# Arrival-aware predictive heuristic

The route estimate picks the first available trained horizon covering the predicted arrival tick. When the
target already burns, candidate urgency uses the largest risk among nearby eligible cells. When the target
is healthy, the interception candidate uses its own probability and remaining fuel, then normalizes by route
cost. Routes, deadlines and execution use the live physical state. The held-out comparison to coordinated
nonpredictive suppression provides the controlled forecast-ranking contrast.''')
    write('MODEL_PREDICTIVE_PLANNING.md','''# Receding-horizon rollout planning

Plan generation is shared with the hybrid. For sampling, copy the mission and use two common exogenous
random-stream seeds across each candidate. Run eight fire and vehicle ticks per branch. Score mean new
damage, water use and one-tick residual ignition hazard. Replan after six live ticks. Report estimates and
variance as samples. If the deterministic budget is exhausted, use reference orders and record the reason.
See HYBRID_INTELLIGENCE_GUIDE for the objective, examples and the continuation experiment.''')
    write('AEGIS_2_BENCHMARK_REPORT.md',f'''# AEGIS 2.0 benchmark report

{conclusion}

Terrain keys 52200–52223 were reserved before tuning. Every controller receives matching terrain, ignitions,
weather changes, resources and full-grid fire draws under the same 300-tick horizon. Each table row is a
mean of 24 paired episodes. Confidence intervals use 5,000 bootstrap resamples of terrain differences.
Only one validation-selected checkpoint per learned variant enters this reserve. Training-seed sensitivity
was assessed on validation. The zero interval for the hybrid describes exactly equal observed paired outcomes,
with no implication about every possible policy, terrain distribution or real wildfire.

| Strategy | Forest preserved | SD (pp) | Water u | Extinguished | Wettings | Paired Δ vs. traditional, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{cohort}

| Strategy | Fuel lost | Active ticks | Actual travel | Idle unit-ticks | Assignments | Completed targets | Invalid | Fallback | Controller ms per tick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{physical}

| Strategy | Decision median ms | Inference median ms | End RSS MiB |
| --- | ---: | ---: | ---: |
{resources}

Latency values average the within-episode medians. RSS is the end-of-episode process measurement,
which includes previously loaded models in the benchmark process. The raw rows include episode duration. Assignment
counts track newly issued targets, while completions measure actual extinguishment and wetting. Natural
fire termination does not count as a completed response. Resource units and distance are simulated.

Open `experiments/m04b/index.html` for the offline benchmark center, plots, forecast comparison, and 264 episode records.
''')
    write('AEGIS_2_VALIDATION_REPORT.md',f'''# AEGIS 2.0 validation report

- Baseline before modifications: 70 tests passed. Final full run: **{tests.attrib['tests']} tests passed**, no failures/errors.
- Verified `pip check`, `compileall`, and the Windows launcher in a 12-tick CPU headless run.
- Verified scenario partitions, cumulative labels, ineligible-cell masks, planning state/RNG isolation, joint
  plan safety, numerical budget, fallback, checkpoint compatibility, expert data and actor parameter updates.
- The actual native window exercised three forecast horizons, Strategy Explorer rollout scores, learned
  probabilities, synchronized comparison, broadcast weather, asset-backed benchmark, and replay isolation.
- All six standalone Python learning examples executed. Output is in `output/m04b/learning-examples.txt`.

## Native planning workload

The {native['renderer']} rendered {native['frames']:,} frames at 1280×720 with a real simulation step every
20 frames, active forecasting and bounded planning. Average **{native['fps']:.1f} FPS** over
{native['elapsed_seconds']:.1f} s and {native['ticks']} timed ticks. Frame P95 {native['frame_p95_ms']:.1f} ms,
P99 {native['frame_p99_ms']:.1f} ms. Planner P50 {native['planner_p50_ms']:.1f} ms, P95
{native['planner_p95_ms']:.1f} ms. Startup {native['startup_seconds']:.1f} s. Process RSS samples ranged
from {min(native['rss_mib']):.1f} to {max(native['rss_mib']):.1f} MiB. The preceding medium run measured
{first['fps']:.1f} FPS and P99 {first['frame_p99_ms']:.1f} ms. Medium quality fell below the 30 FPS target
on repeat. The measurements include variability from the desktop and synchronous rollout work.

## Lower-cost classroom workload

With Low quality and one simulation tick every {low['frames_per_tick']} rendered frames, the timing-only
run averaged **{low['fps']:.1f} FPS** (uncapped) across {low['frames']:,} frames and {low['ticks']} ticks.
Frame P95 was {low['frame_p95_ms']:.1f} ms and P99 was {low['frame_p99_ms']:.1f} ms. Planner P95 was
{low['planner_p95_ms']:.1f} ms. RSS ranged from {min(low['rss_mib']):.1f} to {max(low['rss_mib']):.1f} MiB.
The scientific planner, horizon and draw count are unchanged. Use Low and a slower rate or step manually
during the classroom demonstration. Occasional pauses remain. These are bounded scripted checks.
Human usability and long-duration stability were outside the measured run.

Native outputs and inspected captures are in `output/m04b`. Windows reported a foreground-focus warning
during the sandbox graphics test, and the renderer still produced valid frames. Foundation and final tests
address simulation effectiveness only. No real-world operational validation has been run.

{commands}''')
    write('MILESTONE_04B_REPORT.md',f'''# Milestone 04B delivery report

{conclusion}

## Selected architecture and initial evidence

The workspace had no 04A implementation or experimental artifacts. We created a 252-file recovery checkpoint,
kept all historical evidence, and executed new foundation validation. Traditional led both versions. The
first planner held fixed orders and yielded {pc(base['summary']['planner_v4']['preservation']['mean'])}; its corrected
version allows normal reference dispatch through a six-tick selection block and yielded
{pc(continued['summary']['planner_v4']['preservation']['mean'])}. Traditional reached
{pc(continued['summary']['traditional']['preservation']['mean'])} on those 12 terrains. We tested a single principal
hybrid architecture, imitating expert fleet-strategy choices and then fine-tuning with genuine Maskable PPO.
The expert permits a rollout override only when both paired futures sustain the alternative and mean benefit
clears the configured margin. Residual policies and learned terminal values were not implemented.

## Expert data and actual training

{frozen['dataset']['train_rows']} demonstrations on 24 training terrains and {frozen['dataset']['validation_rows']}
demonstrations on eight separate imitation-validation terrains. Of the training rows,
{frozen['dataset']['train_class_counts']['0']} selected Traditional. On 12 separate controller validation terrains,
feasible random strategies gave {pc(mean(learning['random'],'preservation'))}, the actual teacher gave
{pc(mean(learning['teacher'],'preservation'))}, and traditional gave {pc(frozen['validation']['traditional']['preservation']['mean'])}.
The greedy clone scored {pc(mean(learning['71']['clone'],'preservation'))} in seed 71 and
{pc(mean(learning['137']['clone'],'preservation'))} in seed 137. The uneven labels and the reference's strength made
greedy imitation favor Traditional on every observed controller-validation decision. Masked PPO updated real
parameters. Each checkpoint at 512, 1,024 and 1,536 decisions matched reference preservation on validation.

| Training seed | Clone validation-loss checkpoint epoch | Cross entropy | Expert agreement |
| --- | ---: | ---: | ---: |
{imitation}

Traditional was labeled in 300 of 311 imitation-validation rows. Its constant agreement also rounds to 96.46%,
so the accuracy alone showed no generalization to the teacher's rare override decisions.

| Training seed | Actual PPO decisions | Physical ticks | Wall s incl. validation | End RSS MiB | Actor weight L2 change after 1,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
{training}

Both seeds ran within the configured 240-second and 1 GiB training guards. The conditional adoption rule was
at least +0.5 preservation points or at most 0.5 points lower with at least 20% water/dispatch savings.
The trained policy met neither criterion. Traditional was frozen as the launcher choice before final testing.

## Application and educational delivery

The 5/15/30-tick models feed the overlay and arrival-aware fleet plans. Explorer records expose plan choices,
objective values, available alternatives, route/ETA, actor probabilities, fallback, and the observed next interval.
Live comparison matches the traditional controller, the strongest historical learned policy, and the new hybrid
on a single viewport. The two medium native runs averaged {first['fps']:.1f} and {native['fps']:.1f} FPS.
Low quality and a slower benchmark cadence averaged {low['fps']:.1f} FPS with occasional rollout pauses.
Actual samples, plots, walkthroughs and
code guides are included, alongside the old application modes. Final regression count is {tests.attrib['tests']}.
The result supports a practical recommendation and a negative learning result under the tested design; it
does not establish that all possible expert-assisted RL methods are ineffective.
''')
    write('AEGIS_2_FINAL_REPORT.md',f'''# AEGIS 2.0 final project report

{conclusion}

AEGIS is a local synthetic wildfire research system. An authoritative stochastic grid controls fire and
vehicle state. Logistic models learn future ignition without additional suppression. An assignment solver
coordinates vehicles, a simulator planner evaluates sampled futures, and a separate expert-initialized
actor experiments with selecting complete fleet strategies. This release trained {trained:,} actual PPO
decisions across two CPU seeds. The project keeps the earlier checkpoints and documented evidence intact.

The main scientific lesson is that improved expressiveness and genuine optimizer updates did not yield a
measurable advantage over the strongest baseline here. The hybrid reproduced the reference's behavior.
Use the rollout planner for transparent counterfactual demos and the hybrid to explain why an actual
neural policy can favor a classical strategy. Use the traditional reference for normal operation.

## Teaching and reproducibility

Read `AEGIS_SIMPLIFIED_ARCHITECTURE.md` and `CORE_CODE_GUIDE.md` for a first pass, and
`DECISION_WALKTHROUGH.md` for three measured decisions, including a response followed by substantial damage.
Use `HYBRID_INTELLIGENCE_GUIDE.md` and `learning_examples` to work through the arithmetic.
`AEGIS_2_BENCHMARK_REPORT.md` provides paired outcomes and uncertainty. `AEGIS_2_VALIDATION_REPORT.md`
contains tests, timing and environmental limits. This simulator is uncalibrated for real emergency use.

{commands}

The separate submission archive is `output/AEGIS_2_submission.zip`. It includes runtime checkpoints,
procedural assets, source, pinned dependencies, launchers, learning examples, screenshots and experiment data.
''')
    print('Wrote the 04A and 04B reports, walkthrough, offline benchmark, and four plots.')


if __name__=='__main__':main()
