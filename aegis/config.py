"""Validated configuration; JSON is a YAML 1.2 subset."""
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from aegis.simulation.presets import PRESETS

BASE_MODES = ('traditional', 'none', 'dqn', 'predictive')
FINAL_MODES = ('standard_v3', 'predictive_v3')
FLEET_MODES = ('reference_v4','coordinated_v4','risk_v4','mixed_v4','planner_v4','clone_v4','hybrid_v4')
MODE_LABELS = {'traditional':'Traditional', 'none':'No intervention', 'dqn':'Standard DQN · M02',
               'predictive':'Predictive DQN · M02', 'standard_v3':'Standard learned', 'predictive_v3':'Predictive learned'}
MODE_LABELS.update(dict(zip(FLEET_MODES,('Periodic traditional','Coordinated','Predictive fleet','Mixed fleet',
                                      'Rollout planner','Cloned strategy selector','Hybrid PPO selector'))))


@dataclass(frozen=True)
class Config:
    size: int = 40
    seed: int = 42
    mode: str = "traditional"
    wind_direction: float = 35.0
    wind_speed: float = 2.0
    moisture: float = .22
    spread_rate: float = .16
    fuel_consumption: float = .035
    record_limit: int = 300
    preset: str | None = None

    def __post_init__(self):
        if not 12 <= self.size <= 128:
            raise ValueError("size must be between 12 and 128")
        if self.seed < 0 or self.mode not in (*BASE_MODES, *FINAL_MODES, *FLEET_MODES):
            raise ValueError('Seed must be nonnegative and mode must be a supported controller')
        if self.preset is not None and self.preset not in PRESETS:
            raise ValueError('Unknown demonstration preset')
        for name in ("wind_direction", "wind_speed", "moisture", "spread_rate", "fuel_consumption"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.wind_speed <= 20 or not 0 <= self.moisture <= 1:
            raise ValueError("invalid wind speed or moisture")
        if not 0 < self.spread_rate <= 1 or not 0 < self.fuel_consumption <= 1:
            raise ValueError("invalid fire rates")
        if not 2 <= self.record_limit <= 5000:
            raise ValueError("record_limit must be 2..5000")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def as_dict(self):
        return asdict(self)
