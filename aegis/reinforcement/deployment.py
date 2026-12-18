"""Actual trained Q-network strategic decisions, integrated with operational units."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3 import DQN
from aegis.prediction.service import PredictionService
from aegis.prediction.features import SCHEMA
from .observation import observation,OBS_SCHEMA
from .strategic import execute
from .reward import ledger,reward_components

MODELS=Path(__file__).resolve().parents[2]/'models'


class LearnedController:
    def __init__(self,mode,model_root=MODELS):
        torch.set_num_threads(2)
        directory=Path(model_root)/mode
        if not (directory/'metadata.json').exists() or not (directory/'best.zip').exists():
            raise FileNotFoundError(f'{mode} trained policy missing. Run: python lab.py rl-train --mode {mode}')
        self.metadata=json.loads((directory/'metadata.json').read_text())
        self.selection=json.loads((directory/'best_selection.json').read_text()) if (directory/'best_selection.json').exists() else {}
        if self.metadata['mode']!=mode or self.metadata['observation_schema']!=OBS_SCHEMA:
            raise ValueError('Policy observation/mode metadata incompatible')
        if mode=='predictive' and self.metadata.get('prediction_schema')!=SCHEMA:
            raise ValueError('Policy predictor schema incompatible')
        self.model=DQN.load(directory/'best.zip',device='cpu')
        if self.model.observation_space.shape!=(len(observation_dummy()),) or self.model.action_space.n!=34:
            raise ValueError('Policy spaces incompatible')
        self.predictor=PredictionService() if mode=='predictive' else None
        if self.predictor and self.metadata.get('prediction_sha256')!=self.predictor.artifact_sha256:
            raise ValueError('Policy was trained with a different predictor artifact')
        self.mode=mode;self.interval=self.metadata['interval'];self.last_tick=None
        self.before=None;self.previous_action={'valid':True};self.total_reward=0.

    def assign(self,env):
        tick=env.time-1
        if self.last_tick is not None and tick-self.last_tick<self.interval:return
        parts={}
        if self.before is not None:
            parts=reward_components(env,self.before,self.previous_action)
            self.total_reward+=sum(parts.values())
        before=time.perf_counter()
        risk=self.predictor.predict(env) if self.predictor else None
        obs=observation(env,risk,self.metadata['max_ticks'],current_tick=tick)
        with torch.no_grad():
            q=self.model.q_net(torch.as_tensor(obs[None],device='cpu')).cpu().numpy()[0]
        if not np.isfinite(q).all():raise ValueError('Nonfinite Q values')
        action=int(np.argmax(q))
        self.before=ledger(env);diagnostic=execute(env,action);self.previous_action=diagnostic
        self.last_tick=tick
        if risk is not None:
            env.prediction=risk;env.prediction_tick=tick
            env.prediction_meta={'horizon':5,'model':self.predictor.name}
        top=np.argsort(q)[-5:][::-1]
        env.ai={'controller':self.mode,'tick':tick,'action':action,'decoded':diagnostic,
                'top_q':[{'action':int(i),'q':float(q[i])} for i in top],
                'reward_components':parts,'total_reward':self.total_reward,
                'model':f'{self.mode}/best.zip','training_decisions':self.selection.get('decisions',self.metadata['decisions_total']),
                'inference_ms':(time.perf_counter()-before)*1000,
                'sectors':obs[:90].reshape(9,10).tolist()}


def observation_dummy():
    from .observation import OBS_SIZE
    return np.zeros(OBS_SIZE)
