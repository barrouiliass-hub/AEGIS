"""Seed-separated, detached, no-additional-intervention five-tick labels."""
import copy
import json
from pathlib import Path
import time
import numpy as np
from aegis.config import Config
from aegis.simulation.environment import Environment
from aegis.simulation.state import Cell,Terrain
from aegis.simulation import fire_model
from .features import extract,eligible,SCHEMA,NAMES


def scenario(seed,mode='none',recording=False):
    rng=np.random.default_rng(seed+77123)
    config=Config(seed=int(seed),mode=mode,moisture=float(rng.uniform(.08,.45)),
                  wind_direction=float(rng.uniform(0,360)),wind_speed=float(rng.uniform(0,8)))
    env=Environment(config,recording=recording)
    s=env.state
    s.status[s.status==Cell.BURNING]=Cell.HEALTHY
    s.intensity[:]=0;s.burn_history[:]=False
    s.fuel *= rng.uniform(.55,1)
    positions=np.argwhere((s.terrain==Terrain.FOREST)&(np.indices(s.status.shape)[0]>s.size//4)
                         &(np.indices(s.status.shape)[0]<s.size//4+13)
                         &(np.indices(s.status.shape)[1]<s.size//4+12))
    for p in positions[rng.choice(len(positions),size=3,replace=False)]:
        env.ignite(tuple(map(int,p)))
    return env


def future_labels(env,horizon=5,seed=0,remaining=None):
    if horizon<1 or (remaining is not None and remaining<horizon):
        raise ValueError('A complete positive horizon is required; partial horizons are dropped')
    state=copy.deepcopy(env.state)
    weather=copy.deepcopy(env.weather)
    rng=np.random.default_rng(seed)
    mask=eligible(env.state)
    outcomes=np.zeros_like(mask)
    for _ in range(horizon):
        fire_model.step(state,weather,env.config,rng)
        outcomes |= state.status==Cell.BURNING
    return (outcomes&mask).astype(np.uint8),mask


def generate(destination='data/wildfire.npz',train=48,calibration=10,validation=12,test=16):
    started=time.perf_counter()
    partitions={'train':range(1000,1000+train),'calibration':range(3000,3000+calibration),
                'validation':range(4000,4000+validation),'test':range(5000,5000+test)}
    all_seeds=[s for values in partitions.values() for s in values]
    if len(set(all_seeds))!=len(all_seeds):raise ValueError('Overlapping scenario seed groups')
    payload={};summary={};examples=[]
    for partition,seeds in partitions.items():
        xs,ys,groups=[],[],[]
        for seed in seeds:
            env=scenario(seed,'traditional' if seed%2 else 'none')
            for tick in range(41):
                if tick in (0,4,8,12,20,30,40):
                    y,mask=future_labels(env,5,seed=seed*1000+tick)
                    x=extract(env.state,env.weather)[mask.ravel()]
                    labels=y[mask]
                    xs.append(x);ys.append(labels);groups.append(np.full(len(labels),seed,np.int32))
                    if partition=='test' and tick==12 and len(examples)<3:
                        examples.append({'seed':seed,'snapshot':env.snapshot(),'labels':y.tolist()})
                if tick<40:env.step()
        x=np.concatenate(xs);y=np.concatenate(ys);g=np.concatenate(groups)
        payload.update({partition+'_x':x,partition+'_y':y,partition+'_groups':g})
        summary[partition]={'seeds':list(seeds),'rows':len(y),'positive':int(y.sum()),
            'negative':int((y==0).sum()),'prevalence':float(y.mean()),'missing':int(np.isnan(x).sum()),
            'invalid':int((~np.isfinite(x)).sum()),'bytes':x.nbytes+y.nbytes+g.nbytes,
            'feature_min':x.min(axis=0).tolist(),'feature_max':x.max(axis=0).tolist(),'feature_mean':x.mean(axis=0).tolist()}
        print(partition,summary[partition]['rows'],'rows',summary[partition]['positive'],'positive',flush=True)
    path=Path(destination);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**payload)
    manifest={'schema':SCHEMA,'features':NAMES,'horizon':5,'partitions':summary,
              'seconds':time.perf_counter()-started,'file_bytes':path.stat().st_size,
              'semantics':'Healthy forest/fuel at t; any new burning in t+1..t+5; suppressed excluded; full horizons only; constant weather; independent no-additional-suppression rollout RNG.',
              'observation_ticks':[0,4,8,12,20,30,40],'sources':'Even seeds uncontrolled, odd seeds previously traditional; same seed never crosses partitions.'}
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
    path.with_name('prediction_examples.json').write_text(json.dumps(examples))
    return manifest
