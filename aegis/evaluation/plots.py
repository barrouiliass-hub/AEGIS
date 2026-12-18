"""Export figures exclusively from actual local experiment artifacts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import precision_recall_curve,roc_curve
from aegis.prediction.service import PredictionService
from aegis.simulation.state import State
from aegis.simulation.weather import Weather
from types import SimpleNamespace


def generate_plots():
    out=Path('experiments/plots');out.mkdir(parents=True,exist_ok=True)
    report=json.loads(Path('models/prediction/evaluation.json').read_text())
    fig,ax=plt.subplots(figsize=(6,4))
    ax.plot([0,1],[0,1],'k--',label='perfect calibration')
    for name,data in report['models'].items():
        if name=='climatology':continue
        curve=data['test']['reliability'];ax.plot(curve['predicted'],curve['observed'],'o-',label=name)
    ax.set(xlabel='Mean predicted probability',ylabel='Observed ignition frequency',title='Held-out reliability (quantile bins)')
    ax.legend();fig.tight_layout();fig.savefig(out/'calibration.png',dpi=150);plt.close(fig)
    examples=json.loads(Path('data/prediction_examples.json').read_text());predictor=PredictionService()
    threshold=joblib.load('models/prediction/deployed.joblib')['threshold']
    for i,example in enumerate(examples):
        snap=example['snapshot'];arrays={k:np.asarray(v) for k,v in snap['arrays'].items()}
        env=SimpleNamespace(state=State(**arrays),weather=Weather(snap['weather']['direction'],snap['weather']['speed']))
        p=predictor.predict(env);labels=np.asarray(example['labels'])
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        axes[0].imshow(np.asarray(snap['arrays']['status'])==1,cmap='gray_r',origin='lower');axes[0].set_title('Observed current fire')
        image=axes[1].imshow(p,vmin=0,vmax=1,cmap='magma',origin='lower');axes[1].set_title('Learned five-tick risk')
        false_alarm=np.argwhere((p>=threshold)&(labels==0))
        missed=np.argwhere((p<threshold)&(labels==1))
        if len(false_alarm):axes[1].scatter(false_alarm[:,1],false_alarm[:,0],s=12,facecolors='none',edgecolors='cyan',label='false alarm')
        if len(missed):axes[1].scatter(missed[:,1],missed[:,0],s=12,marker='x',color='lime',label='missed ignition')
        axes[1].legend(fontsize=7,loc='lower right')
        axes[2].imshow(labels,vmin=0,vmax=1,cmap='Oranges',origin='lower');axes[2].set_title('Actual independent future ignitions')
        fig.colorbar(image,ax=axes[1],fraction=.046);fig.suptitle(f'First reserved test examples, seed {example["seed"]}; no example selection by quality')
        fig.tight_layout();fig.savefig(out/f'prediction_{i}.png',dpi=150);plt.close(fig)
    data=np.load('data/wildfire.npz');fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ('logistic','forest','forest_balanced'):
        artifact=joblib.load(f'models/prediction/{name}.joblib')
        probabilities=artifact['model'].predict_proba(data['test_x'])[:,1]
        precision,recall,_=precision_recall_curve(data['test_y'],probabilities)
        fpr,tpr,_=roc_curve(data['test_y'],probabilities)
        axes[0].plot(recall,precision,label=name);axes[1].plot(fpr,tpr,label=name)
    axes[0].axhline(data['test_y'].mean(),ls='--',color='gray',label='prevalence')
    axes[0].set(xlabel='Recall',ylabel='Precision',title='Reserved test precision-recall')
    axes[1].set(xlabel='False-positive rate',ylabel='True-positive rate',title='Reserved test ROC')
    for ax in axes:ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'prediction_curves.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for mode in ('dqn','predictive'):
        path=Path(f'models/{mode}/episodes.jsonl')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if rows:
            rewards=np.array([r['reward'] for r in rows]);window=min(20,len(rows))
            smoothed=np.convolve(rewards,np.ones(window)/window,mode='valid')
            axes[0].plot([r['decisions'] for r in rows][window-1:],smoothed,label=mode)
        val=json.loads(Path(f'models/{mode}/validation.json').read_text())
        axes[1].plot([r['decisions'] for r in val],[r['mean_reward'] for r in val],'o-',label=mode)
    axes[0].set(title='Training return (20-episode moving mean)',xlabel='RL decisions',ylabel='Return')
    axes[1].set(title='Held-out validation return',xlabel='RL decisions',ylabel='Mean return')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    result=json.loads(Path('experiments/controllers.json').read_text())['summary']
    names=list(result)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(names,[result[m]['preservation']['mean'] for m in names],
         yerr=[result[m]['preservation']['std'] for m in names],capsize=4)
    ax.set(ylim=(0,1.05),ylabel='Undamaged forest fraction',title='Held-out controller comparison (mean ± episode SD)')
    fig.tight_layout();fig.savefig(out/'controllers.png',dpi=150);plt.close(fig)
