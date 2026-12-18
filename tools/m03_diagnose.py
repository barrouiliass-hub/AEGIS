"""Trace the historical selected checkpoints on the new validation terrain pool."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from stable_baselines3 import DQN
from aegis.reinforcement.gym_env import WildfireEnv
from aegis.reinforcement.interfaces import decode_action


def diagnose():
    torch.set_num_threads(1)
    output = Path('experiments/m03')
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in ('dqn', 'predictive'):
        directory = Path('models') / mode
        model = DQN.load(directory / 'best.zip', device='cpu')
        model.load_replay_buffer(directory / 'replay.pkl')
        buffer = model.replay_buffer
        count = buffer.size()
        action_counts = Counter(map(int, buffer.actions[:count].reshape(-1)))
        replay = {'count': count, 'actions': dict(action_counts),
                  'reward_quantiles': np.quantile(buffer.rewards[:count], [0,.25,.5,.75,1]).tolist(),
                  'obs_minmax': [float(buffer.observations[:count].min()), float(buffer.observations[:count].max())]}
        env = WildfireEnv(mode == 'predictive')
        episode_rows = []
        for seed in range(42000, 42012):
            obs, _ = env.reset(seed=seed, options={'scenario_seed': seed})
            trace = []
            while True:
                action = int(model.predict(obs, deterministic=True)[0])
                kind, vehicle, sector = decode_action(action)
                obs, reward, terminated, truncated, info = env.step(action)
                trace.append({'tick': env.env.time, 'action': action, 'kind': kind,
                              'vehicle': vehicle, 'sector': sector, 'decision': info['action'],
                              'reward': reward, 'parts': info['reward_components'], 'damage': info['damage'],
                              'water': info['water'], 'travel': info['travel'],
                              'units': [u.snapshot() for u in env.env.units]})
                if terminated or truncated:
                    break
            episode_rows.append({'seed': seed, 'trace': trace, 'summary': info})
        results[mode] = {'replay': replay, 'episodes': episode_rows,
                         'validation': json.loads((directory / 'validation.json').read_text()),
                         'progress': [json.loads(line) for line in (directory / 'progress.jsonl').read_text().splitlines()]}
        print(mode, 'decisions', sum(len(row['trace']) for row in episode_rows), flush=True)
    (output / 'historical_diagnosis.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    diagnose()
