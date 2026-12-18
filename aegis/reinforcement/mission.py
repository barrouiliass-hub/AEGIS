"""Versioned decision environment used by both final-policy candidates."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from aegis.agents.baseline import NoIntervention
from aegis.prediction.dataset import scenario
from aegis.prediction.service import PredictionService
from aegis.simulation.fire_model import ignition_probabilities
from aegis.simulation.state import Cell, Terrain
from .options import ACTION_COUNT, FEATURE_COUNT, ActionOptions, observe

GAMMA = .99
INTERVAL = 4
MAX_TICKS = 300
TRAIN_TERRAINS = tuple(range(41000, 41128))
VALIDATION_TERRAINS = tuple(range(42000, 42012))
FINAL_TERRAINS = tuple(range(43000, 43032))
TRAINING_SEEDS = (71, 137, 211)


def mission_ledger(env):
    return dict(damage=int(env.state.burn_history.sum()), fuel=float(env.state.fuel.sum()),
                water=sum(u.water_used for u in env.units), distance=sum(u.distance_traveled for u in env.units),
                suppression=sum(u.extinguished for u in env.units), wetting=sum(u.wetted for u in env.units))


def threat(env, forest):
    hazard = ignition_probabilities(env.state, env.weather, env.config.spread_rate)
    return -20 * float(hazard.sum()) / forest


def mission_reward(before, after, forest, diagnostic, phi_before, phi_after, terminal):
    return {
        'damage': -100 * max(0, after['damage'] - before['damage']) / forest,
        'fuel': -5 * max(0, before['fuel'] - after['fuel']) / forest,
        'water': -.0001 * (after['water'] - before['water']),
        'travel': -.0001 * (after['distance'] - before['distance']),
        'invalid': -.08 * int(not diagnostic['valid']),
        'reassignment': -.003 * diagnostic['reassignment'],
        'preservation': 5 * (1 - after['damage'] / forest) if terminal else 0.,
        'threat': GAMMA * (0. if terminal else phi_after) - phi_before,
    }


def make_training_mission(seed, strategy='learned', easy=False):
    env = scenario(seed, 'none' if strategy == 'none' else 'traditional')
    if strategy not in ('traditional','none'):
        env.controller = NoIntervention()
    if easy:
        state = env.state
        active = np.argwhere(state.status == Cell.BURNING)
        closest = min(active, key=lambda p: sum(abs(int(a)-b) for a,b in zip(p,env.units[0].position)))
        state.status[state.status == Cell.BURNING] = Cell.HEALTHY
        state.burn_history[:] = False
        state.intensity[:] = 0
        env.ignite(tuple(map(int, closest)))
        env.set_weather(env.weather.direction, min(env.weather.speed, 3.))
    return env


class MissionEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, predictive=False, terrain_seeds=TRAIN_TERRAINS, curriculum=0, strategy='learned',
                 max_ticks=MAX_TICKS, interval=INTERVAL, shaping=True, make_observation=True, predictor=None):
        super().__init__()
        if not terrain_seeds or interval < 1 or max_ticks < 1:
            raise ValueError('Mission requires seeds, a positive decision interval and tick limit')
        self.predictor = (predictor or PredictionService()) if predictive else None
        self.terrain_seeds = tuple(terrain_seeds)
        self.curriculum = curriculum
        self.strategy = strategy
        self.make_observation = make_observation
        self.max_ticks = max_ticks
        self.interval = interval
        self.shaping = shaping
        self.total_ticks = self.total_decisions = 0
        self.easy_episodes = self.full_episodes = 0
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Box(0, 1, (FEATURE_COUNT,), np.float32)

    def _observe(self):
        self.options = ActionOptions(self.env) if self.strategy not in ('none','traditional','legacy') else None
        if not self.make_observation:
            return np.zeros(FEATURE_COUNT, dtype=np.float32)
        risk = self.predictor.predict(self.env) if self.predictor else None
        return observe(self.env, self.options, risk, max_ticks=self.max_ticks)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        chosen = (options or {}).get('terrain_seed', int(self.np_random.choice(self.terrain_seeds)))
        self.easy = self.total_decisions < self.curriculum
        self.easy_episodes += int(self.easy)
        self.full_episodes += int(not self.easy)
        self.env = make_training_mission(chosen, self.strategy, easy=self.easy)
        self.forest = int(np.count_nonzero(self.env.state.terrain == Terrain.FOREST))
        self.initial_fuel = float(self.env.state.fuel.sum())
        self.reward_total = 0.
        self.active_ticks = self.assignments = self.invalid = self.reassignments = self.decisions = 0
        self.action_counts = np.zeros(ACTION_COUNT, dtype=np.int32)
        self.route_costs = []
        self.reward_totals = {}
        return self._observe(), {'terrain_seed': chosen, 'easy': self.easy}

    def action_masks(self):
        return self.options.mask.copy()

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('Action outside versioned Discrete(61)')
        env = self.env
        before = mission_ledger(env)
        phi_before = threat(env, self.forest) if self.shaping else 0.
        if self.options is not None:
            diagnostic = self.options.apply(env, action)
        elif self.strategy == 'legacy':
            from .strategic import execute
            diagnostic = execute(env, action)
        else:
            diagnostic = {'valid': True, 'reassignment': 0, 'command': self.strategy}
        self.action_counts[action] += 1
        if diagnostic['valid'] and diagnostic['command'] in ('suppress','intercept'):
            self.assignments += 1
            self.route_costs.append(diagnostic['route_cost'])
        elif diagnostic['valid'] and diagnostic['command']=='assign':
            self.assignments += 1
        self.invalid += int(not diagnostic['valid'])
        self.reassignments += diagnostic['reassignment']
        outcome = 'ongoing'
        for _ in range(self.interval):
            if env.time == 40 and not self.easy:
                env.set_weather((env.config.seed * 17) % 360, 5)
            if env.time == 80 and not self.easy:
                for point in ((18,16),(22,18)):
                    env.ignite(point)
            self.active_ticks += int(np.any(env.state.status == Cell.BURNING))
            env.step()
            self.total_ticks += 1
            if env.state.burn_history.sum() / self.forest >= .8:
                outcome = 'severe destruction'
            elif (self.easy or env.time > 80) and not np.any(env.state.status == Cell.BURNING):
                outcome = 'low-damage containment' if env.state.burn_history.sum() / self.forest <= .10 else 'fire terminated'
            elif env.time >= self.max_ticks:
                outcome = 'timeout'
            if outcome != 'ongoing':
                break
        final = outcome != 'ongoing'
        after = mission_ledger(env)
        phi_after = threat(env, self.forest) if self.shaping and not final else 0.
        parts = mission_reward(before, after, self.forest, diagnostic, phi_before, phi_after, final)
        step_reward = float(sum(parts.values()))
        for name, value in parts.items():
            self.reward_totals[name] = self.reward_totals.get(name, 0.) + value
        self.reward_total += step_reward
        self.total_decisions += 1
        self.decisions += 1
        info = dict(outcome=outcome, tick=env.time, active_ticks=self.active_ticks,
                    containment_tick=env.time if outcome == 'low-damage containment' else None,
                    preservation=1-after['damage']/self.forest, damage=after['damage']/self.forest,
                    fuel_loss=self.initial_fuel-after['fuel'], water=after['water'], suppression=after['suppression'],
                    wetting=after['wetting'], useful_intervention=bool(after['suppression'] or after['wetting']),
                    travel=after['distance'], assignments=self.assignments, invalid=self.invalid,
                    reassignments=self.reassignments, return_total=self.reward_total, decisions=self.decisions,
                    action_counts=self.action_counts.tolist(), last_action=diagnostic, reward_components=self.reward_totals.copy(),
                    mean_route_cost=float(np.mean(self.route_costs)) if self.route_costs else None)
        return self._observe(), step_reward, final and outcome != 'timeout', outcome == 'timeout', info
