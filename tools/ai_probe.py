"""Measure interval cost using held-out validation scenarios and reproducible random actions."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from aegis.reinforcement.gym_env import WildfireEnv

results=[]
for interval in (2,4,8):
    for predictive in (False,True):
        env=WildfireEnv(predictive,interval=interval)
        start=time.perf_counter();ticks=decisions=0;returns=[]
        for seed in (20010,20011,20012):
            obs,_=env.reset(seed=seed,options={'scenario_seed':seed});rng=np.random.default_rng(seed);done=False;total=0
            while not done:
                _,reward,term,trunc,info=env.step(int(rng.integers(34)));ticks+=info['simulation_ticks'];decisions+=1
                done=term or trunc;total+=reward
            returns.append(total)
        seconds=time.perf_counter()-start
        results.append({'interval':interval,'predictive':predictive,'decisions':decisions,'ticks':ticks,'seconds':seconds,
                        'decisions_per_second':decisions/seconds,'mean_random_return':float(np.mean(returns))})
Path('experiments').mkdir(exist_ok=True)
Path('experiments/interval_probe.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
