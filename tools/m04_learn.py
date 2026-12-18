"""Teacher trajectories, masked behavior cloning, and bounded PPO fine-tuning."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gymnasium
import numpy as np
import psutil
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
import torch
from aegis.agents.fleet_controller import ACTION_SCHEMA, OBSERVATION_SCHEMA
from aegis.prediction.horizons import ForecastFamily
from aegis.reinforcement.hybrid import StrategyEnv, policy_output
from tools.m04_benchmark import TRAIN, VALIDATION, run_episode, save_json, summarize

OUT=Path('experiments/m04b')
MODELS=Path('models/m04b')
SEEDS=(71,137)
DECISIONS=1536


def demonstrations(seeds):
    env=StrategyEnv(seeds)
    xs,masks,actions,records=[],[],[],[]
    for seed in seeds:
        obs,_=env.reset(seed=seed,options={'terrain_seed':seed})
        while True:
            chosen,rollouts,calls=env.expert()
            mask=env.action_masks()
            xs.append(obs);masks.append(mask);actions.append(chosen)
            record=dict(terrain_seed=seed,tick=env.env.time,observation=obs.tolist(),mask=mask.tolist(),expert=chosen,
                        candidates=[plan.inspection() if plan else None for plan in env.plans],rollouts=rollouts,
                        rollout_ticks=calls,
                        weather={'direction':env.env.weather.direction,'speed':env.env.weather.speed},
                        vehicles=[u.snapshot() for u in env.env.units])
            obs,reward,end,truncated,info=env.step(chosen)
            record.update(reward=reward,outcomes={key:info[key] for key in ('damage','water','suppression','wetting','tick')})
            records.append(record)
            if end or truncated:break
        print('Expert trajectories',seed,len(xs),flush=True)
    return np.asarray(xs),np.asarray(masks),np.asarray(actions),records


def fit_clone(model, train, validation, seed, epochs=20):
    x,masks,y=(torch.as_tensor(data) for data in train[:3])
    vx,vm,vy=(torch.as_tensor(data) for data in validation[:3])
    optimizer=torch.optim.Adam(model.policy.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    history=[]
    best=float('inf'); weights=None
    for epoch in range(epochs):
        for indices in np.array_split(rng.permutation(len(x)),max(1,len(x)//64)):
            distribution=model.policy.get_distribution(x[indices],action_masks=masks[indices].numpy())
            loss=-distribution.log_prob(y[indices]).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            distribution=model.policy.get_distribution(vx,action_masks=vm.numpy())
            valid_loss=float(-distribution.log_prob(vy).mean())
            agreement=float((distribution.mode()==vy).float().mean())
        history.append(dict(epoch=epoch+1,validation_loss=valid_loss,agreement=agreement))
        if valid_loss<best:
            best=valid_loss;weights=deepcopy(model.policy.state_dict())
    model.policy.load_state_dict(weights)
    return history


class Limits(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory=directory
        self.started=time.perf_counter()
        self.reason=None

    def _on_step(self):
        if self.num_timesteps%64==0:
            elapsed=time.perf_counter()-self.started
            rss=psutil.Process().memory_info().rss/2**20
            loss=self.model.logger.name_to_value.get('train/policy_gradient_loss')
            with (self.directory/'progress.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(decisions=self.num_timesteps,time=elapsed,rss_mib=rss,
                    reward=float(self.locals['rewards'][0]),policy_loss=float(loss) if loss is not None else None))+'\n')
            if elapsed>240 or rss>1024:
                self.reason='Reached 240-second time or 1024-MiB resident-memory guard'
                return False
        return True


def closed_loop(strategy,seeds,seed=71):
    env=StrategyEnv(seeds);rng=np.random.default_rng(seed)
    result=[]
    for terrain in seeds:
        obs,_=env.reset(seed=terrain,options={'terrain_seed':terrain})
        counts=Counter()
        while True:
            if strategy=='expert':
                action=env.expert()[0]
            elif strategy=='random':
                action=int(rng.choice(np.flatnonzero(env.action_masks())))
            else:
                probabilities=policy_output(strategy,obs,env.action_masks())
                action=int(np.argmax(probabilities))
            counts[action]+=1
            obs,_,end,truncated,info=env.step(action)
            if end or truncated:break
        result.append(dict(terrain_seed=terrain,preservation=info['preservation'],water=info['water'],
                           fallback=env.fallbacks,decisions=dict(counts),ticks=info['tick']))
    return result


def validation_score(rows):
    return float(np.mean([row['preservation'] for row in rows]))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
    if (OUT/'frozen-selection.json').exists():raise FileExistsError('Preserve the frozen experiment')
    foundation=json.loads(Path('experiments/m04a/foundation-continuation.json').read_text())
    foundation_best=max(foundation['summary'],key=lambda name:foundation['summary'][name]['preservation']['mean'])
    print('Corrected foundation leader:',foundation_best,flush=True)
    train=demonstrations(TRAIN[:24]); validation=demonstrations(TRAIN[24:])
    np.savez_compressed(OUT/'demonstrations.npz', train_x=train[0],train_mask=train[1],train_y=train[2],
                       validation_x=validation[0],validation_mask=validation[1],validation_y=validation[2])
    with (OUT/'expert-trajectories.jsonl').open('w',encoding='utf-8') as stream:
        for partition,data in (('train',train),('validation',validation)):
            for record in data[3]:stream.write(json.dumps(dict(partition=partition,**record))+'\n')
    trials={'random':closed_loop('random',VALIDATION),'teacher':closed_loop('expert',VALIDATION)}
    forecasts=ForecastFamily()
    for seed in SEEDS:
        directory=MODELS/f'seed-{seed}';directory.mkdir(exist_ok=False)
        env=StrategyEnv(TRAIN[:24])
        model=MaskablePPO('MlpPolicy',env,seed=seed,device='cpu',n_steps=128,batch_size=64,n_epochs=4,
                          gamma=.99,learning_rate=.00015,ent_coef=.018,policy_kwargs={'net_arch':{'pi':[32,32],'vf':[32,32]}})
        log=fit_clone(model,train,validation,seed)
        model.save(directory/'clone.zip')
        clone_trials=closed_loop(model,VALIDATION)
        weights=deepcopy(model.policy.state_dict()); started=time.perf_counter();cases=[]
        callback=Limits(directory)
        for i in range(3):
            model.learn(DECISIONS//3,callback=callback,reset_num_timesteps=False)
            path=directory/f'ppo-{model.num_timesteps}.zip'
            model.save(path)
            rows=closed_loop(model,VALIDATION)
            cases.append(dict(file=path.relative_to(MODELS).as_posix(),step=model.num_timesteps,validation=rows,
                              score=validation_score(rows)))
            print(seed,'fine tuning',model.num_timesteps,round(cases[-1]['score'],5),flush=True)
            if callback.reason:break
        changed=any(not torch.equal(weights[name],p) for name,p in model.policy.state_dict().items())
        if not changed:raise RuntimeError('PPO parameters did not change from clone')
        trials[str(seed)]=dict(clone=clone_trials,clone_history=log,ppo=cases,changed=changed,decisions=model.num_timesteps,
                               ticks=env.total_ticks,seconds=time.perf_counter()-started,rss_mib=psutil.Process().memory_info().rss/2**20,
                               stopped=callback.reason)
        save_json(OUT/'learning.json',trials)
    clone_seed=max(SEEDS,key=lambda seed:validation_score(trials[str(seed)]['clone']))
    ppo_seed,best_ppo=max(((seed,entry) for seed in SEEDS for entry in trials[str(seed)]['ppo']),key=lambda row:row[1]['score'])
    def artifact(file,seed,kind,updates):
        return dict(file=file,seed=seed,kind=kind,updates=updates,sha256=hashlib.sha256((MODELS/file).read_bytes()).hexdigest(),
                    action_schema=ACTION_SCHEMA,observation_schema=OBSERVATION_SCHEMA,forecast_sha256=forecasts.digests)
    deployment={'clone_v4':artifact(f'seed-{clone_seed}/clone.zip',clone_seed,'behavior clone',0),
                'hybrid_v4':artifact(best_ppo['file'],ppo_seed,'expert-initialized Maskable PPO',best_ppo['step'])}
    save_json(MODELS/'deployment.json',deployment)
    rows=[]
    for mode in ('traditional','coordinated_v4','risk_v4','mixed_v4','planner_v4','clone_v4','hybrid_v4'):
        rows.extend(run_episode(mode,terrain) for terrain in VALIDATION)
        print('Validation deployment',mode,flush=True)
    summary=summarize(rows)
    references=('traditional','coordinated_v4','risk_v4','mixed_v4','planner_v4')
    reference=max(references,key=lambda mode:summary[mode]['preservation']['mean'])
    original,hybrid=summary[reference],summary['hybrid_v4']
    gain=hybrid['preservation']['mean']-original['preservation']['mean']
    savings=max((1-hybrid[key]['mean']/original[key]['mean'] for key in ('water','dispatch_cost_ms_per_tick')
                 if original[key]['mean']>0),default=0.)
    recommended='hybrid_v4' if (gain>=.005 or (gain>=-.005 and savings>=.20)) else reference
    save_json(OUT/'frozen-selection.json',dict(reference=reference,recommended=recommended,gain=gain,resource_savings=savings,
        validation=summary,episodes=rows,foundation_leader=foundation_best,deployment=deployment,
        dataset=dict(train_seeds=list(TRAIN[:24]),validation_seeds=list(TRAIN[24:]),train_rows=len(train[2]),
                     validation_rows=len(validation[2]),train_class_counts=dict(Counter(map(int,train[2]))),
                     validation_class_counts=dict(Counter(map(int,validation[2])))),
        rule='At least +0.5 pp preservation or no more than 0.5 pp loss with at least 20% water or dispatch time savings.'))
    print('Frozen',recommended,'against',reference,flush=True)


if __name__=='__main__':main()
