"""Load verified final checkpoints and expose actual actor or Q outputs."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN

from aegis.prediction.service import PredictionService
from .mission import MAX_TICKS, mission_ledger, mission_reward, threat
from .options import ACTION_COUNT, ACTION_SCHEMA, FEATURE_COUNT, FEATURE_SCHEMA, ActionOptions, observe

MODEL_ROOT = Path(__file__).resolve().parents[2] / 'models' / 'm03'


@lru_cache(maxsize=8)
def load_network(path, algorithm, digest):
    torch.set_num_threads(1)
    implementation = {'ppo': MaskablePPO, 'dqn': DQN}[algorithm]
    model = implementation.load(path, device='cpu')
    if model.action_space.n != ACTION_COUNT or model.observation_space.shape != (FEATURE_COUNT,):
        raise ValueError('Final policy network spaces do not match the current simulator')
    model.policy.set_training_mode(False)
    return model


class FinalController:
    def __init__(self, mode, root=MODEL_ROOT):
        path = Path(root) / 'deployment.json'
        if not path.is_file():
            raise FileNotFoundError('Final models unavailable. See the README for trained model files.')
        try:
            self.metadata = json.loads(path.read_text(encoding='utf-8'))[mode]
            artifact = path.parent / self.metadata['checkpoint']
            self.algorithm = self.metadata['algorithm']
            self.interval = self.metadata['interval']
            if (self.metadata['action_schema'] != ACTION_SCHEMA or self.metadata['observation_schema'] != FEATURE_SCHEMA
                    or self.algorithm not in ('ppo','dqn') or self.interval < 1
                    or self.metadata['predictive'] != (mode == 'predictive_v3')):
                raise ValueError('Final action/observation schema is incompatible')
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if digest != self.metadata['checkpoint_sha256']:
                raise ValueError('Final checkpoint digest does not match its metadata')
            self.predictor = PredictionService() if mode == 'predictive_v3' else None
            if self.predictor and self.predictor.artifact_sha256 != self.metadata['predictor_sha256']:
                raise ValueError('Final predictive policy expects a different predictor artifact')
            self.model = load_network(str(artifact), self.algorithm, digest)
        except (KeyError, TypeError, OSError) as error:
            raise ValueError(f'Cannot load final model for {mode}: {error}') from error
        self.mode = mode
        self.previous_tick = -self.interval
        self.before = self.previous = None
        self.phi_before = self.total = 0.

    def assign(self, env):
        tick = env.time - 1
        if tick - self.previous_tick < self.interval:
            return
        started = time.perf_counter()
        forest = int(np.count_nonzero(env.state.terrain == 0))
        phi = threat(env, forest)
        state_totals = mission_ledger(env)
        parts = {}
        if self.before is not None:
            parts = mission_reward(self.before, state_totals, forest, self.previous, self.phi_before, phi, False)
            self.total += sum(parts.values())
        options = ActionOptions(env)
        risk = self.predictor.predict(env) if self.predictor else None
        if risk is not None:
            env.prediction, env.prediction_tick = risk, tick
            env.prediction_meta = {'horizon':5,'model':self.predictor.name}
        features = observe(env, options, risk, clock=tick, max_ticks=MAX_TICKS)
        inputs = torch.as_tensor(features[None, :])
        with torch.no_grad():
            if self.algorithm == 'ppo':
                distribution = self.model.policy.get_distribution(inputs, action_masks=options.mask)
                scores = distribution.distribution.probs.cpu().numpy()[0]
                value = float(self.model.policy.predict_values(inputs).item())
            else:
                scores = self.model.q_net(inputs).cpu().numpy()[0]
                value = None
        if not np.isfinite(scores).all():
            raise ValueError('Learned policy returned nonfinite scores')
        proposed = int(scores.argmax())
        # PPO assigns exactly zero probability to unavailable options. Vanilla DQN retains invalid no-ops.
        action = proposed if self.algorithm == 'dqn' or options.mask[proposed] else 33
        decision = options.apply(env, action)
        leaders = np.argsort(scores)[::-1]
        if self.algorithm == 'ppo':
            leaders = leaders[options.mask[leaders]]
        env.ai = {'controller': self.mode, 'algorithm': self.algorithm, 'tick': tick, 'action': action,
                  'decoded': decision, 'critic': value, 'feasible': int(options.mask.sum()),
                  'mask': options.mask.tolist(), 'scores': scores.tolist(),
                  'ranked_actions': [{'action': int(i), 'score': float(scores[i])} for i in leaders[:5]],
                  'reward_components': parts, 'total_reward': self.total, 'sectors': features[:90].reshape(9,10).tolist(),
                  'targets': [list(option.target) for option in options.options if option is not None and option.target],
                  'model': self.metadata['checkpoint'], 'training_seed': self.metadata['seed'],
                  'training_decisions': self.metadata['selected_decisions'], 'inference_ms': (time.perf_counter()-started)*1000}
        self.before, self.phi_before, self.previous, self.previous_tick = state_totals, phi, decision, tick
