"""Measure headless deployment and optionally run historical agents on reserved terrains."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
import torch
from stable_baselines3 import DQN
from aegis.config import Config
from aegis.prediction.service import PredictionService
from aegis.reinforcement.mission import FINAL_TERRAINS, MissionEnv
from aegis.reinforcement.observation import observation
from aegis.simulation.environment import Environment
from aegis.simulation.presets import configure_preset
from tools.m03_train import dump


def runtime():
    root=Path('output/m03');root.mkdir(parents=True,exist_ok=True)
    result={}
    for mode in ('traditional','standard_v3','predictive_v3'):
        predictor=PredictionService() if mode=='predictive_v3' else None
        config=configure_preset(Config(mode=mode),'multiple')
        start=time.perf_counter();env=Environment(config,recording=False);startup=time.perf_counter()-start
        inference=[];prediction=[];steps=900;started=time.perf_counter()
        for tick in range(steps):
            if tick%150==0:
                env.set_weather(tick%360,4+(tick%3),.21)
                for point in ((17,14),(21,16),(23,18)):
                    env.ignite(point)
            env.step()
            if env.ai and env.ai['tick']==env.time-1:inference.append(env.ai['inference_ms'])
            if predictor and tick%15==0:
                previous_key=predictor.key
                before=time.perf_counter()
                predictor.predict(env)
                elapsed_prediction=(time.perf_counter()-before)*1000
                if predictor.key!=previous_key:
                    prediction.append(elapsed_prediction)
        elapsed=time.perf_counter()-started
        result[mode]=dict(ticks=steps,seconds=elapsed,ticks_per_second=steps/elapsed,startup_seconds=startup,
                          prediction_p50_ms=float(np.median(prediction)) if prediction else None,
                          uncached_prediction_batches=len(prediction),
                          prepared_policy_p50_ms=float(np.median(inference)) if inference else None,
                          rss_mib=psutil.Process().memory_info().rss/2**20)
    if any(k.startswith(('panda3d','direct.')) for k in sys.modules):raise RuntimeError('Unexpected graphics import')
    dump(root/'headless.json',result)
    print(json.dumps(result,indent=2))


def historical():
    result={}
    rows=[]
    for mode in ('dqn','predictive'):
        model=DQN.load(f'models/{mode}/best.zip',device='cpu')
        predictor=PredictionService() if mode=='predictive' else None
        env=MissionEnv(strategy='legacy',make_observation=False)
        for seed in FINAL_TERRAINS:
            env.reset(seed=seed,options={'terrain_seed':seed})
            while True:
                forecast=predictor.predict(env.env) if predictor else None
                action=int(model.predict(observation(env.env,forecast,max_ticks=300),deterministic=True)[0])
                _,_,end,trunc,info=env.step(action)
                if end or trunc:break
            rows.append(dict(strategy=mode,terrain_seed=seed,**info))
        group=[r for r in rows if r['strategy']==mode]
        result[mode]={metric:float(np.mean([row[metric] for row in group])) for metric in ('preservation','water','travel','invalid','suppression','assignments')}
        print(mode,result[mode],flush=True)
    dump(Path('experiments/m03/legacy_on_reserved.json'),dict(summary=result,episodes=rows,terrain_seeds=list(FINAL_TERRAINS),
         protocol='Original Milestone 02 checkpoint and action decoder on the final protocol, with current shared vehicle safety and metrics. No tuning.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    historical() if args.legacy else runtime()
