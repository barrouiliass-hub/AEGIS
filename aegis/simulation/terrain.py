"""Smooth procedural terrain with guaranteed connected deployment/station roads."""
import numpy as np
from .state import State, Terrain, Cell


def generate(size, rng, moisture=.22):
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    elevation = np.zeros_like(x)
    for _ in range(9):
        cx, cy = rng.uniform(-.15, 1.15, 2)
        width = rng.uniform(.06, .25)
        elevation += rng.uniform(1, 5) * np.exp(-((x-cx)**2 + (y-cy)**2)/(2*width**2))
    elevation += .25 * np.sin(x*18) * np.cos(y*14)
    elevation -= elevation.min()
    elevation *= 8 / max(elevation.max(), 1)
    river = np.abs(x - (.72 + .055*np.sin(y*9))) < .028
    elevation[river] -= .25
    terrain = np.full((size, size), Terrain.FOREST, np.uint8)
    terrain[river] = Terrain.WATER
    # One connected road network; bridge cells are deliberately roads, not water.
    road_row = size // 4
    terrain[road_row, :] = Terrain.ROAD
    terrain[:, size//4] = Terrain.ROAD
    stations = [(road_row, 2), (road_row, size-3)]
    deploy = [(road_row, 3), (road_row, 4), (road_row, 5)]
    density = np.clip(.65+.22*np.sin(x*13+y*5)+rng.normal(0, .1, x.shape), .15, 1)
    damp = np.clip(moisture + .08*np.sin(y*7) + river*.3, 0, 1)
    fuel = (.65 + .35*density).astype(np.float32)
    blocked = terrain != Terrain.FOREST
    fuel[blocked] = 0
    density[blocked] = 0
    status = np.where(blocked, Cell.NONCOMBUSTIBLE, Cell.HEALTHY).astype(np.uint8)
    state = State(elevation.astype(np.float32), density.astype(np.float32), damp.astype(np.float32),
                  fuel, terrain, status, np.zeros_like(fuel), np.zeros_like(blocked), np.zeros_like(fuel))
    return state, stations, deploy
