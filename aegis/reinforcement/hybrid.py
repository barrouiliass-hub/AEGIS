"""Behavior clone and on-policy fleet strategy integration, with guarded artifact loading."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import MaskablePPO
import torch

from aegis.agents.baseline import NoIntervention, TraditionalController
from aegis.agents.fleet import DECISION_INTERVAL, STRATEGIES, apply_plan, fleet_candidates, score_plans
from aegis.agents.fleet_controller import ACTION_SCHEMA, OBSERVATION_SCHEMA, OBSERVATION_SIZE, strategy_observation
from aegis.prediction.horizons import ForecastFamily
from .mission import MissionEnv

MODEL_DIR = Path(__file__).resolve().parents[2]/'models'/'m04b'


def policy_output(model, observation, mask):
    with torch.no_grad():
        distribution = model.policy.get_distribution(torch.as_tensor(observation[None,:]),action_masks=mask)
        scores = distribution.distribution.probs.cpu().numpy()[0]
    if not np.isfinite(scores).all() or np.any(scores[~mask]!=0) or not np.isclose(scores.sum(),1):
        return None
    return scores


@lru_cache(maxsize=4)
def network(path,digest):
    torch.set_num_threads(1)
    model=MaskablePPO.load(path,device='cpu')
    if model.action_space.n!=len(STRATEGIES) or model.observation_space.shape!=(OBSERVATION_SIZE,):
        raise ValueError('Hybrid checkpoint action or observation shape mismatch')
    return model


def load_policy(mode, forecast_digests, root=MODEL_DIR):
    root=Path(root)
    try:
        metadata=json.loads((root/'deployment.json').read_text(encoding='utf-8'))[mode]
        path=root/metadata['file']
        if (metadata['action_schema']!=ACTION_SCHEMA or metadata['observation_schema']!=OBSERVATION_SCHEMA
                or metadata['forecast_sha256']!=forecast_digests):
            raise ValueError('Hybrid checkpoint schema or predictor mismatch')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=metadata['sha256']:
            raise ValueError('Hybrid checkpoint digest mismatch')
    except (KeyError, OSError, TypeError) as exc:
        raise ValueError(f'Hybrid model unavailable: {exc}') from exc
    return network(str(path),digest),metadata


class StrategyEnv(gym.Env):
    """One of five complete strategies, no rollout scores in the actor observation."""
    metadata={'render_modes':[]}

    def __init__(self,seeds,forecast=None,max_ticks=300):
        super().__init__()
        self.simulator=MissionEnv(terrain_seeds=tuple(seeds),strategy='traditional',interval=DECISION_INTERVAL,
                                  max_ticks=max_ticks,make_observation=False)
        self.forecast=forecast if forecast is not None else ForecastFamily()
        self.observation_space=spaces.Box(0,1,(OBSERVATION_SIZE,),np.float32)
        self.action_space=spaces.Discrete(len(STRATEGIES))
        self.total_ticks=0

    def _refresh(self):
        forecast=self.forecast.all(self.env)
        self.plans,self.rejected=fleet_candidates(self.env,forecast)
        self.obs=strategy_observation(self.env,self.plans,forecast)
        return self.obs.copy()

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        _,info=self.simulator.reset(seed=seed,options=options)
        self.env=self.simulator.env
        self.fallbacks=0
        return self._refresh(),info

    def action_masks(self):
        return np.array([plan is not None for plan in self.plans],dtype=bool)

    def expert(self):
        """Request a conservative deviation from the validated traditional reference."""
        selected,reports,fallback,calls=score_plans(self.env,self.plans,seed_tick=self.env.time+1)
        if selected and not fallback:
            reference=reports[0]
            candidate=reports[selected]
            advantage=np.asarray(reference['sample_scores'])-candidate['sample_scores']
            if advantage.mean()<.5 or np.any(advantage<0):
                selected=0
        return selected,reports,calls

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('Strategy index outside the action space')
        chosen=int(action)
        fallback=self.plans[chosen] is None or not apply_plan(self.env,self.plans[chosen])
        if fallback:
            self.fallbacks+=1
            chosen=0
            apply_plan(self.env,self.plans[0])
        self.env.controller=TraditionalController() if chosen==0 else NoIntervention()
        before=self.env.time
        _,reward,end,truncated,info=self.simulator.step(33)
        self.total_ticks+=self.env.time-before
        info['strategy']=chosen
        info['fallback']=fallback
        return self._refresh(),reward,end,truncated,info
