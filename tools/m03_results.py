"""Generate plots and an offline benchmark center from saved observations."""
from html import escape
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from aegis.evaluation.benchmark_artifact import load_benchmark

ROOT=Path('experiments/m03')
PLOTS=ROOT/'plots'
COLORS=('#647c80','#427574','#9ba5a0','#b69568','#33877d','#d17b47')
NAMES={'none':'No intervention','traditional':'Traditional','random_all':'Random / all',
       'random_feasible':'Random / feasible','standard':'Standard PPO','predictive':'Predictive PPO'}


def save(fig,name):
    fig.tight_layout()
    fig.savefig(PLOTS/f'{name}.png',dpi=155,facecolor='white')
    plt.close(fig)


def plot_all(final):
    PLOTS.mkdir(parents=True,exist_ok=True)
    summary=final['summary']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    modes=list(NAMES)
    for ax,metric,title in zip(axes,('preservation','water'),('Forest preserved (%)','Water used (simulation units)')):
        scale=100 if metric=='preservation' else 1
        values=[summary[m][metric]['mean']*scale for m in modes]
        sd=[summary[m][metric]['terrain_sd']*scale for m in modes]
        ax.barh(list(NAMES.values()),values,xerr=sd,color=COLORS,capsize=3)
        ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
        if metric=='preservation':ax.set_xlim(0,100)
    fig.suptitle('Reserved terrains · mean ± between-terrain standard deviation')
    save(fig,'final-controllers')

    fig,ax=plt.subplots(figsize=(8,3.5))
    pairs=[('Predictive − standard','paired_predictive_minus_standard'),('Standard − traditional','paired_standard_minus_traditional'),
           ('Predictive − traditional','paired_predictive_minus_traditional')]
    for i,(name,key) in enumerate(pairs):
        row=final[key];lo,hi=np.array(row['interval_95'])*100
        ax.hlines(i,lo,hi,color=COLORS[i+3],linewidth=2);ax.plot(100*row['mean'],i,'o',color=COLORS[i+3])
    ax.set_yticks(range(3),[p[0] for p in pairs]);ax.axvline(0,ls='--',color='#829295')
    ax.set(xlabel='Forest preserved difference (percentage points)',title='Paired means and 95% crossed bootstrap intervals')
    ax.invert_yaxis();save(fig,'paired-differences')

    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for i,folder in enumerate(sorted((ROOT/'final').iterdir())):
        validation=json.loads((folder/'validation.json').read_text())
        color=COLORS[4 if folder.name.startswith('standard') else 5]
        style=('-','--',':')[i%3]
        axes[0].plot([row['decisions'] for row in validation],[100*row['score'] for row in validation],
                     linestyle=style,marker='o',color=color,label=folder.name)
        episodes=[json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
        returns=np.array([row['return_total'] for row in episodes]);span=20
        axes[1].plot([row['training_decision'] for row in episodes][span-1:],
                     np.convolve(returns,np.ones(span)/span,mode='valid'),ls=style,color=color)
    axes[0].set(title='Validation preservation by training seed',ylabel='Forest preserved (%)',xlabel='Strategic decisions')
    axes[1].set(title='Training return · 20-episode mean',ylabel='Mission return',xlabel='Strategic decisions')
    for ax in axes:ax.grid(alpha=.22)
    axes[0].legend(fontsize=8,ncol=2)
    save(fig,'learning-curves')

    categories=('Suppress','Intercept','Refill','Hold','Maintain')
    fig,ax=plt.subplots(figsize=(9,4))
    for i,kind in enumerate(('random_all','random_feasible','standard','predictive')):
        a=summary[kind]['actions'];count=sum(a)
        fractions=np.array([sum(a[:27]),sum(a[34:]),sum(a[27:30]),sum(a[30:33]),a[33]])/count
        ax.bar(np.arange(5)+.18*(i-1.5),fractions*100,width=.17,label=NAMES[kind],color=COLORS[i+2])
    ax.set_xticks(range(5),categories);ax.set(ylabel='Share of decisions (%)',title='Action selections on reserved terrains')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.22);save(fig,'actions')

    fig,ax=plt.subplots(figsize=(9,4))
    terms=('damage','fuel','water','travel','invalid','reassignment','preservation','threat')
    for i,kind in enumerate(('traditional','standard','predictive')):
        group=[row for row in final['episodes'] if row['strategy']==kind]
        observed=[np.mean([row['reward_components'][term] for row in group]) for term in terms]
        ax.bar(np.arange(len(terms))+.26*(i-1),observed,width=.25,label=NAMES[kind],color=COLORS[(1,4,5)[i]])
    ax.set_xticks(range(len(terms)),terms,rotation=20);ax.set(ylabel='Mean summed contribution',title='Mission reward components')
    ax.legend(fontsize=8);ax.axhline(0,color='#829295',linewidth=.7);save(fig,'reward')

    fig,ax=plt.subplots(figsize=(8,4))
    for kind in ('dqn-flat','ppo-flat','ppo-staged'):
        training=json.loads((ROOT/'candidates'/kind/'validation.json').read_text())
        ax.plot([r['decisions'] for r in training],[r['score']*100 for r in training],marker='o',label=kind)
    ax.set(ylabel='Validation forest preserved (%)',xlabel='Strategic decisions',title='Equal-budget diagnostic candidates')
    ax.legend();ax.grid(alpha=.22);save(fig,'candidate-validation')

    data=json.loads(Path('models/prediction/evaluation.json').read_text())
    fig,ax=plt.subplots(figsize=(6,4.5))
    ax.plot([0,1],[0,1],ls='--',color='#999999',label='Identity')
    for name in ('logistic','forest','forest_balanced'):
        row=data['models'][name]['test']['reliability']
        ax.plot(row['predicted'],row['observed'],'o-',label=name)
    ax.set(xlim=(0,.12),ylim=(0,.12),xlabel='Predicted probability',ylabel='Observed frequency',title='Milestone 02 held-out reliability · reused predictor')
    ax.legend(fontsize=8);ax.grid(alpha=.22);save(fig,'prediction-calibration')


def write_html(final):
    historical=json.loads(Path('experiments/controllers.json').read_text())['summary']
    pred=json.loads(Path('models/prediction/evaluation.json').read_text())['models']['logistic']['test']
    pair=final['paired_predictive_minus_standard']
    low,high=[100*x for x in pair['interval_95']]
    rows=''.join(f'<tr><th>{name}</th><td>{r["episodes"]}</td><td>{100*r["preservation"]["mean"]:.2f}%</td>'
                 f'<td>{r["water"]["mean"]:.1f}</td><td>{r["suppression"]["mean"]:.1f}</td>'
                 f'<td>{r["wetting"]["mean"]:.1f}</td><td>{r["invalid"]["mean"]:.2f}</td></tr>'
                 for mode,name in NAMES.items() for r in [final['summary'][mode]])
    history=''.join(f'<tr><th>{escape(mode)}</th><td>{r["episodes"]}</td><td>{100*r["preservation"]["mean"]:.2f}%</td></tr>'
                    for mode,r in historical.items())
    episodes=''.join(f'<tr><td>{NAMES[r["strategy"]]}</td><td>{r["terrain_seed"]}</td><td>{r["training_seed"] or "—"}</td>'
                     f'<td>{100*r["preservation"]:.2f}%</td><td>{r["water"]:.0f}</td><td>{r["tick"]}</td><td>{escape(r["outcome"])}</td></tr>'
                     for r in final['episodes'])
    plots=''.join(f'<figure><img src="plots/{path}.png" alt="{label}" loading="lazy"><figcaption>{label}</figcaption></figure>'
                  for path,label in (('final-controllers','Reserved forest preservation and water'),('paired-differences','Paired uncertainty'),
                                     ('actions','Action selection'),('reward','Reward contribution'),('learning-curves','Final training and validation'),
                                     ('candidate-validation','Candidate validation'),('prediction-calibration','Prediction reliability')))
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AEGIS Benchmark Center</title><style>
:root{{color-scheme:dark;--panel:#152226;--ink:#e6f0ef;--muted:#abc0c0;--teal:#93d3c1;--line:#304348}}
*{{box-sizing:border-box}}body{{margin:0;background:#0c1518;color:var(--ink);font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1260px;margin:auto;padding:32px clamp(18px,4vw,60px) 56px}}nav{{display:flex;gap:20px;flex-wrap:wrap}}
a{{color:var(--teal)}}h1{{font-size:clamp(2rem,5vw,4rem);margin:.14em 0}}h2{{margin:1.2em 0 .35em}}
p{{max-width:80ch;color:var(--muted)}}.eyebrow{{color:var(--teal);letter-spacing:.14em;font-weight:700}}
.cards,.gallery{{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr))}}
.card,figure,details{{padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:8px;margin:0}}
.card strong{{display:block;font-size:1.5rem;color:var(--teal)}}table{{border-collapse:collapse;width:100%;text-align:left}}
td,th{{padding:9px 12px;border-bottom:1px solid var(--line)}}.scroll{{overflow:auto;max-height:450px}}
img{{display:block;width:100%;height:auto;border-radius:4px}}figcaption{{padding-top:7px;color:var(--muted)}}
summary{{cursor:pointer;font-weight:700}}section{{scroll-margin-top:1rem}}
</style><main><nav aria-label="Report sections"><a href="#reserved">Reserved evaluation</a><a href="#plots">Plots</a>
<a href="#historical">Historical evidence</a><a href="#episodes">Episode records</a></nav>
<header><p class="eyebrow">AEGIS / EXPERIMENT RECORD</p><h1>Benchmark center</h1>
<p>Paired wildfire simulations under identical terrain, initial conditions, and exogenous schedules.</p></header>
<div class="cards"><div class="card"><strong>{len(final['final_terrains'])} terrains</strong>Reserved final evaluation</div>
<div class="card"><strong>{len(final['training_seeds'])} training seeds</strong>Independent fits per final controller</div>
<div class="card"><strong>{100*pair['mean']:+.2f} percentage points</strong>Predictive − standard · 95% interval [{low:+.2f}, {high:+.2f}]</div></div>
<section id="reserved"><h2>Reserved scenario results</h2><div class="scroll"><table><thead><tr><th>Controller</th><th>Episodes</th><th>Preservation</th>
<th>Water units</th><th>Extinguished</th><th>Preventive wettings</th><th>Invalid</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>{escape(final['protocol'])}</p></section>
<section id="plots"><h2>Experiment plots</h2><div class="gallery">{plots}</div></section>
<section id="historical"><h2>Historical Milestone 02 results</h2><p>These exploratory scenarios use a different terrain pool and policy schema.</p>
<table><thead><tr><th>Controller</th><th>Episodes</th><th>Preservation</th></tr></thead><tbody>{history}</tbody></table>
<p>The unchanged five-tick Logistic Regression predictor achieved held-out AP {pred['average_precision']:.4f},
F1 {pred['f1']:.4f}, ROC-AUC {pred['roc_auc']:.4f} and Brier {pred['brier']:.6f} in Milestone 02.</p></section>
<section id="episodes"><h2>Episode records</h2><details><summary>Expand {len(final['episodes'])} paired episode records</summary><div class="scroll"><table>
<thead><tr><th>Controller</th><th>Terrain</th><th>Training seed</th><th>Preserved</th><th>Water</th><th>End tick</th><th>Outcome</th></tr></thead>
<tbody>{episodes}</tbody></table></div></details><p><a href="final_benchmark.json">JSON experiment records</a></p></section></main></html>'''
    (ROOT/'index.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    final=load_benchmark(ROOT/'final_benchmark.json')
    plot_all(final)
    write_html(final)
    print(f'Wrote {ROOT / "index.html"} and {len(list(PLOTS.glob("*.png")))} evidence plots')
