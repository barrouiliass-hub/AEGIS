"""Central strategic Gymnasium wrapper; authoritative physics reused unchanged."""
import numpy as np
import time
import gymnasium as gym
from gymnasium import spaces
from aegis.agents.baseline import NoIntervention
from aegis.prediction.dataset import scenario
from aegis.prediction.service import PredictionService
from aegis.simulation.state import Cell,Terrain
from .observation import observation,OBS_SIZE
from .strategic import execute
from .reward import ledger,reward_components


class WildfireEnv(gym.Env):
    metadata={'render_modes':[]}

    def __init__(self,predictive=False,seeds=None,interval=4,max_ticks=300,predictor=None,scheduled=True):
        super().__init__()
        self.predictive=predictive;self.seeds=list(seeds or range(10000,10064))
        self.interval=interval;self.max_ticks=max_ticks;self.scheduled=scheduled
        if interval<1 or max_ticks<1:raise ValueError('Positive interval/limit required')
        self.predictor=(predictor or PredictionService()) if predictive else None
        self.action_space=spaces.Discrete(34)
        self.observation_space=spaces.Box(0,1,shape=(OBS_SIZE,),dtype=np.float32)
        self.env=None;self.total_ticks=0

    def _observe(self):
        started=time.perf_counter()
        risk=self.predictor.predict(self.env) if self.predictive else None
        self.env.prediction=risk
        self.env.prediction_tick=self.env.time if risk is not None else None
        result=observation(self.env,risk,self.max_ticks)
        self.observation_ms=(time.perf_counter()-started)*1000
        return result

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        chosen=(options or {}).get('scenario_seed',int(self.np_random.choice(self.seeds)))
        self.env=scenario(chosen,'traditional',False)
        self.env.controller=NoIntervention()  # operational units remain active; no greedy strategic override
        self.reward_total=0.;self.invalid_actions=0;self.reassignments=0;self.travel=0;self.decisions=0
        return self._observe(),{'scenario_seed':chosen}

    def exogenous(self):
        if not self.scheduled:return
        if self.env.time==40:self.env.set_weather((self.env.config.seed*17)%360,5)
        if self.env.time==80:
            for p in ((18,16),(22,18)):self.env.ignite(p)

    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('Action outside Discrete(34)')
        before=ledger(self.env);diagnostic=execute(self.env,int(action))
        ticks=0;terminated=False;truncated=False
        for _ in range(self.interval):
            self.exogenous();self.env.step();ticks+=1
            forest=max(1,np.count_nonzero(self.env.state.terrain==Terrain.FOREST))
            destroyed=self.env.state.burn_history.sum()/forest>=.8
            quiet=not np.any(self.env.state.status==Cell.BURNING)
            pending=self.scheduled and self.env.time<=80
            terminated=bool(destroyed or (quiet and not pending))
            truncated=bool(self.env.time>=self.max_ticks and not terminated)
            if terminated or truncated:break
        parts=reward_components(self.env,before,diagnostic,terminated or truncated)
        reward=float(sum(parts.values()));self.reward_total+=reward
        self.invalid_actions+=int(not diagnostic['valid']);self.reassignments+=diagnostic['reassignment']
        self.travel+=sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip(before['positions'],ledger(self.env)['positions']))
        self.total_ticks+=ticks;self.decisions+=1
        info={'action':diagnostic,'reward_components':parts,'simulation_ticks':ticks,'time':self.env.time,
              'total_reward':self.reward_total,'invalid_actions':self.invalid_actions,'reassignments':self.reassignments,
              'travel':self.travel,'success':bool(terminated and quiet and not destroyed),
              'damage':float(self.env.state.burn_history.sum()/forest),'water':sum(u.water_used for u in self.env.units)}
        return self._observe(),reward,terminated,truncated,info
