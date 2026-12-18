from dataclasses import dataclass
from enum import IntEnum
import numpy as np


class Cell(IntEnum):
    HEALTHY = 0
    BURNING = 1
    BURNED = 2
    SUPPRESSED = 3
    NONCOMBUSTIBLE = 4


class Terrain(IntEnum):
    FOREST = 0
    WATER = 1
    ROAD = 2
    ROCK = 3


@dataclass
class State:
    elevation: np.ndarray
    density: np.ndarray
    moisture: np.ndarray
    fuel: np.ndarray
    terrain: np.ndarray
    status: np.ndarray
    intensity: np.ndarray
    burn_history: np.ndarray
    suppression: np.ndarray

    @property
    def size(self):
        return self.status.shape[0]

    def traversable(self):
        return ((self.terrain != Terrain.WATER) & (self.terrain != Terrain.ROCK)
                & (self.status != Cell.BURNING))
