"""Held-out multi-scenario paired comparison using common timed fire draws/schedules."""
import json
from pathlib import Path
import time
import numpy as np
from aegis.agents.baseline import NoIntervention,TraditionalController
from aegis.reinforcement.gym_env import WildfireEnv
from aegis.reinforcement.training import evaluate_policy
from stable_baselines3 import DQN


class TimedTraditional:
    def __init__(self):
        self.controller=TraditionalController();self.milliseconds=0.

    def assign(self,env):
        started=time.perf_counter();self.controller.assign(env)
        self.milliseconds+=(time.perf_counter()-started)*1000


def compare(seeds=range(30000,30012),destination='experiments/controllers.json'):
    import torch
    torch.set_num_threads(2)
    rows=[]
    for mode in ('none','traditional','random','dqn','predictive'):
        predictive=mode=='predictive';wrapper=WildfireEnv(predictive)
        model=DQN.load(f'models/{mode}/best.zip',device='cpu') if mode in ('dqn','predictive') else None
        for seed in seeds:
            obs,_=wrapper.reset(seed=seed,options={'scenario_seed':seed});done=False;total=0;latencies=[];allocation=[];prepared=[]
            rng=np.random.default_rng(seed+9911)
            if mode=='none':
                from dataclasses import replace
                wrapper.env.config=replace(wrapper.env.config,mode='none')
            if mode=='traditional':wrapper.env.controller=TimedTraditional()
            while not done:
                before=time.perf_counter()
                action=int(model.predict(obs,deterministic=True)[0]) if model else int(rng.integers(34)) if mode=='random' else 33
                latencies.append((time.perf_counter()-before)*1000)
                prepared.append(wrapper.observation_ms+latencies[-1])
                allocation_before=wrapper.env.controller.milliseconds if mode=='traditional' else 0.
                obs,reward,term,trunc,info=wrapper.step(action);total+=reward;done=term or trunc
                if mode=='traditional':allocation.append(wrapper.env.controller.milliseconds-allocation_before)
            rows.append({'mode':mode,'seed':seed,'damage':info['damage'],'preservation':1-info['damage'],
                         'water':info['water'],'containment_ticks':info['time'] if info['success'] else None,
                         'success':info['success'],'invalid_actions':info['invalid_actions'],
                         'reassignments':info['reassignments'],'travel':info['travel'],'reward':total,
                         'policy_median_ms':float(np.median(latencies)),
                         'prepared_decision_median_ms':float(np.median(prepared)),
                         'traditional_allocation_median_ms':float(np.median(allocation)) if allocation else None,
                         'predictor_last_ms':wrapper.predictor.latency_ms if wrapper.predictor else 0})
        print('evaluated',mode,flush=True)
    summary={}
    for mode in ('none','traditional','random','dqn','predictive'):
        group=[r for r in rows if r['mode']==mode]
        summary[mode]={'episodes':len(group)}
        for field in ('damage','preservation','water','success','invalid_actions','reassignments','travel','reward','policy_median_ms'):
            values=[float(r[field]) for r in group]
            summary[mode][field]={'mean':float(np.mean(values)),'std':float(np.std(values,ddof=1)) if len(values)>1 else 0}
        times=[r['containment_ticks'] for r in group if r['containment_ticks'] is not None]
        summary[mode]['containment_ticks_successful_mean']=float(np.mean(times)) if times else None
    path=Path(destination);path.parent.mkdir(parents=True,exist_ok=True)
    result={'seeds':list(seeds),'episodes':rows,'summary':summary,
            'protocol':'Same seeded terrain/weather/ignitions, resources, full-grid fire draws per tick; held-out final seeds; 4 ticks/decision; 300 ticks max.'}
    path.write_text(json.dumps(result,indent=2));return result
