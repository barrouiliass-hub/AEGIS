"""Fit and evaluate missing 04A forecast horizons on separated terrain groups."""
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from aegis.prediction.dataset import scenario
from aegis.prediction.features import SCHEMA, NAMES, eligible, extract
from aegis.prediction.horizons import HORIZONS, load_forecast
from aegis.prediction.models import metrics
from aegis.prediction.service import DEFAULT
from aegis.simulation import fire_model
from aegis.simulation.state import Cell

SPLITS={'train':range(46000,46032),'validation':range(46100,46108),'test':range(46200,46212)}


def labels(env, seed):
    state=copy.deepcopy(env.state)
    random=np.random.default_rng(seed)
    ever=np.zeros(state.status.shape,dtype=bool)
    result={}
    for tick in range(1,31):
        fire_model.step(state,env.weather,env.config,random)
        ever |= state.status==Cell.BURNING
        if tick in HORIZONS:
            result[tick]=ever.copy()
    return result


def gather(seeds):
    values=[]
    ys={h:[] for h in HORIZONS}
    for seed in seeds:
        env=scenario(seed,'traditional' if seed%2 else 'none')
        for tick in range(37):
            if tick in (0,6,12,24,36):
                keep=eligible(env.state)
                values.append(extract(env.state,env.weather)[keep.ravel()])
                outcomes=labels(env, seed*100+tick)
                for horizon in HORIZONS:
                    ys[horizon].append(outcomes[horizon][keep])
            if tick<36:env.step()
    return np.concatenate(values),{h:np.concatenate(rows) for h,rows in ys.items()}


def main():
    started=time.perf_counter()
    out=Path('experiments/m04a');out.mkdir(parents=True,exist_ok=True)
    models=Path('models/m04a');models.mkdir(parents=True,exist_ok=True)
    if (out/'forecast-metrics.json').exists():
        raise FileExistsError('Keep existing forecast experiment evidence')
    partitions={name:gather(seeds) for name,seeds in SPLITS.items()}
    x,y=partitions['train']; vx,vy=partitions['validation']; tx,ty=partitions['test']
    model_metrics={}; maps=[]
    for h in HORIZONS:
        if h==5:
            model,name,_=load_forecast(DEFAULT,5)
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=120,random_state=42))
            model.fit(x,y[h])
            name=f'AEGIS logistic · {h} ticks'
            joblib.dump({'model':model,'name':name,'schema':SCHEMA,'features':NAMES,'horizon':h},models/f'horizon-{h}.joblib',compress=3)
        pv=model.predict_proba(vx)[:,1]
        p,r,t=precision_recall_curve(vy[h],pv)
        f1=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
        threshold=float(t[int(np.argmax(f1))])
        pt=model.predict_proba(tx)[:,1];maps.append(pt)
        model_metrics[str(h)]={'name':name,'test':metrics(ty[h],pt,threshold),'validation':metrics(vy[h],pv,threshold)}
        print(h,'test AP',model_metrics[str(h)]['test']['average_precision'],flush=True)
    output={'models':model_metrics,'partitions':{name:{'seeds':list(SPLITS[name]),'rows':len(rows[0]),
            'positives':{h:int(y.sum()) for h,y in rows[1].items()}} for name,rows in partitions.items()},
            'independent_crossing_fraction':float(np.mean((maps[0]>maps[1])|(maps[1]>maps[2]))),
            'seconds':time.perf_counter()-started,'assumptions':'Constant weather and no additional suppression. Existing protection persists.'}
    (out/'forecast-metrics.json').write_text(json.dumps(output,indent=2),encoding='utf-8')


if __name__=='__main__':main()
