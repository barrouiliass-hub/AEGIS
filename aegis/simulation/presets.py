"""Illustrative demonstration presets, independent of experiment terrain partitions."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ScenarioPreset:
    name: str
    seed: int
    moisture: float = .22
    wind_speed: float = 2.
    wind_direction: float = 35.
    water: float = 100.
    extra_ignitions: tuple = ()


PRESETS = {
    'standard': ScenarioPreset('Standard forest', 42),
    'wind': ScenarioPreset('Strong wind', 83, wind_speed=11., wind_direction=62.),
    'dry': ScenarioPreset('Dry forest', 102, moisture=.07),
    'multiple': ScenarioPreset('Multiple ignitions', 64, moisture=.14, extra_ignitions=((.45,.36),(.59,.46),(.61,.22))),
    'limited': ScenarioPreset('Limited water', 57, water=28., extra_ignitions=((.54,.39),)),
    'terrain': ScenarioPreset('Across the river', 108, extra_ignitions=((.63,.86),(.72,.88))),
}


def configure_preset(config, key):
    preset = PRESETS[key]
    return replace(config, preset=key, seed=preset.seed, wind_speed=preset.wind_speed,
                   wind_direction=preset.wind_direction, moisture=preset.moisture)
