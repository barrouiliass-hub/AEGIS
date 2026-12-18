"""Train, validate and save bounded CPU policy runs in independent experiment directories."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from aegis.reinforcement.mission import MissionEnv, GAMMA, VALIDATION_TERRAINS, TRAIN_TERRAINS, INTERVAL, MAX_TICKS
from aegis.reinforcement.options import ACTION_SCHEMA, FEATURE_SCHEMA


def dump(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_model(algorithm, path):
    return {'ppo': MaskablePPO, 'dqn': DQN}[algorithm].load(path, device='cpu')


def choose(algorithm, model, observation, env):
    kwargs = {'action_masks': env.action_masks()} if algorithm == 'ppo' else {}
    return int(model.predict(observation, deterministic=True, **kwargs)[0])


def evaluate(model, algorithm, predictive, seeds=VALIDATION_TERRAINS):
    env = MissionEnv(predictive)
    rows = []
    for seed in seeds:
        observation, _ = env.reset(seed=seed, options={'terrain_seed': seed})
        latencies = []
        while True:
            start = time.perf_counter()
            action = choose(algorithm, model, observation, env)
            latencies.append(1000*(time.perf_counter()-start))
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        rows.append(dict(terrain_seed=seed, inference_ms=float(np.median(latencies)), **info))
    return rows


class Checkpoints(BaseCallback):
    def __init__(self, directory, args, environment, initial=None):
        super().__init__()
        self.directory = directory
        self.args = args
        self.environment = environment
        self.validations = initial or []
        self.best = max((v['score'] for v in self.validations), default=-1.)
        self.started = time.perf_counter()

    def _on_step(self):
        if self.locals['dones'][0]:
            info = {key: value for key, value in self.locals['infos'][0].items()
                    if key not in ('terminal_observation', 'TimeLimit.truncated')}
            with (self.directory/'episodes.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'training_decision': self.num_timesteps, **info})+'\n')
        if self.num_timesteps % 512 == 0:
            loss = {k: float(v) for k,v in self.model.logger.name_to_value.items()
                    if k.startswith('train/') and np.isscalar(v)}
            with (self.directory/'progress.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(decisions=self.num_timesteps, ticks=self.environment.total_ticks,
                                             seconds=time.perf_counter()-self.started, diagnostics=loss))+'\n')
        if self.num_timesteps % self.args.checkpoint == 0:
            self.validate()
        return True

    def validate(self):
        if any(v['decisions'] == self.model.num_timesteps for v in self.validations):
            return
        rows = evaluate(self.model, self.args.algorithm, self.args.predictive, VALIDATION_TERRAINS[:self.args.validation_count])
        score = float(np.mean([r['preservation'] for r in rows]))
        report = dict(decisions=self.model.num_timesteps, score=score, episodes=rows)
        self.validations.append(report)
        dump(self.directory/'validation.json', self.validations)
        if score > self.best:
            self.best = score
            self.model.save(self.directory/'best.zip')
            dump(self.directory/'selection.json', report)
        self.model.save(self.directory/'latest.zip')
        if self.args.algorithm == 'dqn':
            self.model.save_replay_buffer(self.directory/'training_buffer.pkl')
        print(self.directory.name, self.model.num_timesteps, 'validation', round(score,5), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', required=True, choices=['ppo','dqn'])
    parser.add_argument('--predictive', action='store_true')
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--steps', type=int, default=25088)
    parser.add_argument('--checkpoint', type=int, default=8192)
    parser.add_argument('--validation-count', type=int, default=12, choices=range(1,13))
    parser.add_argument('--curriculum', type=int, default=0)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.steps < 512 or args.steps > 200_000 or args.checkpoint < 512 or args.curriculum < 0:
        parser.error('Use a bounded budget (512–200,000 decisions), checkpoint >=512 and nonnegative curriculum')
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(1)
    env = MissionEnv(args.predictive, curriculum=args.curriculum)
    prediction_digest = env.predictor.artifact_sha256 if env.predictor else None
    spec = dict(algorithm=args.algorithm, predictive=args.predictive, seed=args.seed, observation_schema=FEATURE_SCHEMA,
                action_schema=ACTION_SCHEMA, predictor_sha256=prediction_digest, curriculum=args.curriculum, interval=INTERVAL,
                max_ticks=MAX_TICKS, gamma=GAMMA, terrain_training=list(TRAIN_TERRAINS),
                terrain_validation=list(VALIDATION_TERRAINS[:args.validation_count]), device='cpu', torch_threads=1,
                architecture=[64,64])
    old_validations = []
    if args.resume:
        old_spec = json.loads((directory/'spec.json').read_text())
        if spec != old_spec:
            raise ValueError('Resume requires the original policy/schema/seed configuration')
        model = load_model(args.algorithm, directory/'latest.zip')
        model.set_env(env)
        env.total_decisions = model.num_timesteps
        old_validations = json.loads((directory/'validation.json').read_text())
        if args.algorithm == 'dqn':
            model.load_replay_buffer(directory/'training_buffer.pkl')
    elif args.algorithm == 'ppo':
        model = MaskablePPO('MlpPolicy', env, n_steps=512, batch_size=128, n_epochs=5,
                            ent_coef=.025, learning_rate=.0005, gamma=GAMMA, gae_lambda=.95,
                            clip_range=.2, policy_kwargs={'net_arch': {'pi':[64,64], 'vf':[64,64]}},
                            seed=args.seed, device='cpu')
    else:
        model = DQN('MlpPolicy', env, learning_starts=512, train_freq=4, gradient_steps=1,
                    target_update_interval=512, buffer_size=24000, batch_size=64, gamma=GAMMA,
                    learning_rate=.0005, exploration_fraction=.65, exploration_final_eps=.08,
                    policy_kwargs={'net_arch':[64,64]}, device='cpu', seed=args.seed)
    dump(directory/'spec.json', spec)
    original = {key: value.detach().clone() for key,value in model.policy.state_dict().items()}
    process = psutil.Process()
    initial_cpu = sum(process.cpu_times()[:2])
    started = time.perf_counter()
    start_decisions = model.num_timesteps
    callback = Checkpoints(directory, args, env, old_validations)
    model.learn(args.steps, callback=callback, reset_num_timesteps=not args.resume)
    callback.validate()
    model.save(directory/'latest.zip')
    elapsed = time.perf_counter() - started
    changed = any(not torch.equal(original[key], value) for key,value in model.policy.state_dict().items())
    if not changed:
        raise RuntimeError('No learned policy parameters changed')
    if any(key.startswith(('panda3d','direct.')) for key in sys.modules):
        raise RuntimeError('Training unexpectedly imported graphics')
    stats = dict(**spec, decisions=model.num_timesteps, new_decisions=model.num_timesteps-start_decisions,
                 physical_ticks=env.total_ticks, seconds=elapsed, decisions_per_second=(model.num_timesteps-start_decisions)/elapsed,
                 cpu_seconds=sum(process.cpu_times()[:2])-initial_cpu, rss_mib=process.memory_info().rss/2**20,
                 best_score=callback.best, parameters_changed=changed, curriculum_easy_episodes=env.easy_episodes,
                 full_episodes=env.full_episodes, torch=torch.__version__, cuda_build=torch.version.cuda,
                 checkpoint_sha256=hashlib.sha256((directory/'best.zip').read_bytes()).hexdigest())
    dump(directory/'training.json', stats)
    print(directory, 'complete', stats['new_decisions'], 'decisions', round(elapsed,2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
