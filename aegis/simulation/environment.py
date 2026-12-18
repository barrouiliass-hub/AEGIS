from collections import deque
from dataclasses import fields
import copy
import numpy as np
from aegis.config import Config, FINAL_MODES, FLEET_MODES
from .presets import PRESETS
from .terrain import generate
from .weather import Weather
from . import fire_model
from .state import Cell
from aegis.agents.firefighter import Firefighter
from aegis.agents.baseline import NoIntervention, TraditionalController
from aegis.timeline.recorder import Recorder
from aegis.evaluation.metrics import measure


class Environment:
    def __init__(self, config=None, recording=True):
        self.config = config or Config()
        self.recording = recording
        self.controller_factory = None
        self.reset()

    def reset(self):
        terrain_seed, fire_seed = np.random.SeedSequence(self.config.seed).spawn(2)
        self.state, self.stations, deploy = generate(self.config.size, np.random.default_rng(terrain_seed), self.config.moisture)
        self.rng = np.random.default_rng(fire_seed)
        self.weather = Weather(self.config.wind_direction, self.config.wind_speed)
        self.units = [Firefighter(f'ENGINE {i+1:02}', p) for i, p in enumerate(deploy)]
        self.time, self.events = 0, deque(maxlen=100)
        self.controller = TraditionalController() if self.config.mode == 'traditional' else NoIntervention()
        if self.controller_factory:
            self.controller = self.controller_factory()
        elif self.config.mode in ('dqn', 'predictive'):
            from aegis.reinforcement.deployment import LearnedController
            self.controller = LearnedController(self.config.mode)
        elif self.config.mode in FINAL_MODES:
            from aegis.reinforcement.final_policy import FinalController
            self.controller = FinalController(self.config.mode)
        elif self.config.mode in FLEET_MODES:
            from aegis.agents.fleet_controller import FleetController
            self.controller = FleetController(self.config.mode)
        self.recorder = Recorder(self.config.record_limit)
        self.ai = {}
        self.prediction = None
        self.prediction_tick = None
        self.prediction_meta = None
        self.strategy = None
        self._was_burning = False
        # Close enough for response, across the road from deployment.
        if self.config.preset != 'terrain':
            self.ignite((self.config.size//4+4, self.config.size//4+2))
        if self.config.preset:
            preset = PRESETS[self.config.preset]
            for unit in self.units:
                unit.capacity = unit.water = preset.water
            for row, col in preset.extra_ignitions:
                desired = np.array([row, col]) * (self.state.size-1)
                eligible = np.argwhere(self.state.status == Cell.HEALTHY)
                nearest = eligible[np.argmin(np.abs(eligible-desired).sum(axis=1))]
                self.ignite(tuple(map(int, nearest)))
        if self.recording:
            self.recorder.record(self.snapshot())

    def log(self, message):
        self.events.append(f'{self.time:04d}  {message}')

    def ignite(self, pos):
        ok = fire_model.ignite(self.state, tuple(pos))
        if ok:
            self.prediction = None
            self.prediction_tick = None
            self.prediction_meta = None
            self.log(f'Ignition at {tuple(pos)}')
            self._was_burning = True
        return ok

    def set_weather(self, direction, speed, moisture=None):
        if moisture is not None and (not np.isfinite(moisture) or not 0 <= moisture <= 1):
            raise ValueError('moisture must be 0..1')
        self.weather.set(direction, speed)
        self.prediction = None
        self.prediction_tick = None
        self.prediction_meta = None
        if moisture is not None:
            self.state.moisture[:] = moisture
        self.log(f'Weather: {direction%360:.0f} deg / {speed:.1f} wind')

    def step(self):
        self.time += 1
        if self.config.mode != 'none':
            self.controller.assign(self)
            for unit in self.units:
                unit.tick(self)
        fire_model.step(self.state, self.weather, self.config, self.rng)
        # If fire ignites under a stationary vehicle, evacuate next tick using A*.
        for u in self.units:
            if self.config.mode != 'none' and self.state.status[u.position] == Cell.BURNING:
                u.refill_route(self)
        burning = bool(np.any(self.state.status == Cell.BURNING))
        if self._was_burning and not burning:
            self.log('Fire activity ended: no active cells')
        self._was_burning = burning
        if self.recording:
            self.recorder.record(self.snapshot())
        return measure(self)

    def snapshot(self):
        return {'time': self.time, 'seed': self.config.seed, 'mode': self.config.mode,
                'preset': self.config.preset,
                'ai': copy.deepcopy(self.ai), 'prediction': self.prediction.tolist() if self.prediction is not None else None,
                'prediction_tick': self.prediction_tick,
                'prediction_meta': copy.deepcopy(self.prediction_meta),
                'strategy': copy.deepcopy(self.strategy),
                'arrays': {f.name: getattr(self.state, f.name).tolist() for f in fields(self.state)},
                'stations': [list(p) for p in self.stations], 'units': [u.snapshot() for u in self.units],
                'weather': {'direction': self.weather.direction, 'speed': self.weather.speed,
                            'moisture': float(self.state.moisture.mean())},
                'metrics': measure(self), 'events': list(self.events)}
