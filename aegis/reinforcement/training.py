"""Independent genuine SB3 DQNs, validation checkpoint selection and incremental evidence."""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from .gym_env import WildfireEnv
from .observation import OBS_SCHEMA
from aegis.prediction.features import SCHEMA


def evaluate_policy(model,predictive,seeds=(20000,20001,20002,20003),interval=4):
    env=WildfireEnv(predictive,seeds,interval=interval)
    episodes=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed,options={'scenario_seed':seed});done=False;total=0
        while not done:
            action,_=model.predict(obs,deterministic=True)
            obs,reward,term,trunc,info=env.step(int(action));done=term or trunc;total+=reward
        episodes.append({'seed':seed,'reward':total,'damage':info['damage'],'water':info['water'],
                         'success':info['success'],'invalid_actions':info['invalid_actions'],'ticks':env.env.time})
    return episodes


class EvidenceCallback(BaseCallback):
    def __init__(self,directory,predictive,interval,every=2000):
        super().__init__();self.directory=Path(directory);self.predictive=predictive
        self.interval=interval;self.every=every;self.best=-np.inf;self.started=time.perf_counter();self.validations=[]

    def _on_step(self):
        env=self.training_env.envs[0].unwrapped
        if self.locals['dones'][0]:
            info=self.locals['infos'][0]
            with (self.directory/'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps({'decisions':self.num_timesteps,'reward':info['total_reward'],
                    'damage':info['damage'],'invalid_actions':info['invalid_actions'],'ticks':info['time']})+'\n')
        if self.num_timesteps%500==0:
            with (self.directory/'progress.jsonl').open('a') as stream:
                stream.write(json.dumps({'decisions':self.num_timesteps,'simulation_ticks':env.total_ticks,
                    'elapsed':time.perf_counter()-self.started,'epsilon':self.model.exploration_rate})+'\n')
            print(self.directory.name,self.num_timesteps,'decisions',env.total_ticks,'ticks',flush=True)
        if self.num_timesteps%self.every==0:
            results=evaluate_policy(self.model,self.predictive,interval=self.interval)
            score=float(np.mean([e['reward'] for e in results]))
            self.validations.append({'decisions':self.num_timesteps,'mean_reward':score,'episodes':results})
            (self.directory/'validation.json').write_text(json.dumps(self.validations,indent=2))
            self.model.save(self.directory/'latest')
            self.model.save_replay_buffer(self.directory/'replay.pkl')
            if score>self.best:
                self.best=score;self.model.save(self.directory/'best')
                (self.directory/'best_selection.json').write_text(json.dumps(self.validations[-1],indent=2))
        return True


def train_policy(predictive=False,steps=12000,seed=71,interval=4,directory=None,resume=False):
    torch.set_num_threads(2)
    directory=Path(directory or ('models/predictive' if predictive else 'models/dqn'))
    directory.mkdir(parents=True,exist_ok=True)
    previous={}
    if (directory/'metadata.json').exists():
        previous=json.loads((directory/'metadata.json').read_text())
        if not resume:raise FileExistsError('Training run exists; use --resume or a new --directory')
        if previous['mode']!=('predictive' if predictive else 'dqn') or previous['interval']!=interval or previous['observation_schema']!=OBS_SCHEMA:
            raise ValueError('Resume configuration incompatible with saved run')
    env=WildfireEnv(predictive,interval=interval)
    if resume:
        model=DQN.load(directory/'latest.zip',env=env,device='cpu')
        if (directory/'replay.pkl').exists():model.load_replay_buffer(directory/'replay.pkl')
    else:
        model=DQN('MlpPolicy',env,policy_kwargs={'net_arch':[64,64]},learning_rate=.0005,
                  buffer_size=20000,learning_starts=256,batch_size=64,gamma=.98,train_freq=4,
                  gradient_steps=1,target_update_interval=500,exploration_fraction=.6,
                  exploration_final_eps=.05,seed=seed,device='cpu',verbose=0)
    before={name:t.detach().clone() for name,t in model.q_net.state_dict().items()}
    start_decisions=model.num_timesteps;started=time.perf_counter()
    callback=EvidenceCallback(directory,predictive,interval,every=min(2000,max(100,steps)))
    if resume and (directory/'validation.json').exists():
        callback.validations=json.loads((directory/'validation.json').read_text())
    if resume and (directory/'best_selection.json').exists():
        callback.best=json.loads((directory/'best_selection.json').read_text())['mean_reward']
    model.learn(total_timesteps=steps,callback=callback,reset_num_timesteps=not resume)
    elapsed=time.perf_counter()-started
    changed=any(not torch.equal(before[k],t) for k,t in model.q_net.state_dict().items())
    import sys
    if any(k.startswith(('panda3d','direct.')) for k in sys.modules):
        raise RuntimeError('Training must remain independent of Panda3D')
    if not changed:raise RuntimeError('DQN parameters did not update; training is not valid')
    model.save(directory/'latest');model.save_replay_buffer(directory/'replay.pkl')
    if not (directory/'best.zip').exists():
        model.save(directory/'best')
    torch.save({'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),
                'python_rng':random.getstate()},directory/'rng_state.pt')
    result={'mode':'predictive' if predictive else 'dqn','seed':seed,'observation_schema':OBS_SCHEMA,
            'prediction_schema':SCHEMA if predictive else None,'interval':interval,'max_ticks':300,
            'prediction_sha256':env.predictor.artifact_sha256 if predictive else None,
            'decisions_total':model.num_timesteps,'decisions_this_run':model.num_timesteps-start_decisions,
            'simulation_ticks_this_run':env.total_ticks,'seconds_this_run':elapsed,
            'simulation_ticks_total':previous.get('simulation_ticks_total',previous.get('simulation_ticks_this_run',0))+env.total_ticks,
            'seconds_total':previous.get('seconds_total',previous.get('seconds_this_run',0))+elapsed,
            'decisions_per_second':steps/elapsed,'parameters_changed':changed,'torch':torch.__version__,
            'cuda_build':torch.version.cuda,'device':'cpu','threads':torch.get_num_threads(),
            'network':[64,64],'learning_rate':.0005,'batch_size':64,'buffer_size':20000,'gamma':.98,
            'learning_starts':256,'train_freq':4,'gradient_steps':1,'target_update_interval':500,
            'exploration_fraction':.6,'exploration_final_eps':.05,'resumed':resume,
            'resume_semantics':'weights/optimizer/buffer/step-count restored; episodes restart, not bitwise uninterrupted continuation'}
    import psutil
    result['rss_mb']=psutil.Process().memory_info().rss/2**20
    (directory/'metadata.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return result
