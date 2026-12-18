"""Illustrative eight-neighbor hazard model, using synchronous transitions."""
import numpy as np
from .state import Cell, Terrain


def ignition_probabilities(state, weather, spread_rate):
    n = state.size
    survival = np.ones((n, n), np.float64)
    angle = np.deg2rad(weather.direction)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            # Source slice to destination slice: no wrapping at boundaries.
            src = (slice(max(0, -dr), min(n, n-dr)), slice(max(0, -dc), min(n, n-dc)))
            dst = (slice(max(0, dr), min(n, n+dr)), slice(max(0, dc), min(n, n+dc)))
            distance = np.hypot(dr, dc)
            alignment = (dc*np.cos(angle)+dr*np.sin(angle))/distance
            wind = np.exp(np.clip(.12*weather.speed*alignment, -2, 2))
            slope = np.exp(np.clip(.25*(state.elevation[dst]-state.elevation[src])/distance, -1, 1))
            hazard = (spread_rate * wind * slope / distance * state.density[dst]
                      * (1-state.moisture[dst])**1.5 * state.fuel[dst]
                      * state.intensity[src] * (state.status[src] == Cell.BURNING))
            survival[dst] *= 1 - np.clip(hazard, 0, .95)
    probability = np.clip(1-survival, 0, 1)
    eligible = ((state.status == Cell.HEALTHY) & (state.fuel > 0)
                & (state.terrain == Terrain.FOREST) & (state.suppression <= 0))
    return np.where(eligible, probability, 0)


def ignite(state, pos):
    r, c = pos
    if not (0 <= r < state.size and 0 <= c < state.size):
        return False
    if state.status[r, c] != Cell.HEALTHY or state.fuel[r, c] <= 0:
        return False
    state.status[r, c] = Cell.BURNING
    state.intensity[r, c] = .65
    state.burn_history[r, c] = True
    return True


def suppress(state, pos, strength):
    if strength <= 0 or state.status[pos] != Cell.BURNING:
        return False
    state.intensity[pos] = max(0, float(state.intensity[pos])-strength)
    if state.intensity[pos] <= .08:
        state.intensity[pos] = 0
        state.status[pos] = Cell.SUPPRESSED
        state.suppression[pos] = 12
        return True
    return False


def step(state, weather, config, rng):
    burning = state.status == Cell.BURNING
    newly = rng.random(state.status.shape) < ignition_probabilities(state, weather, config.spread_rate)
    state.suppression[:] = np.maximum(0, state.suppression-1)
    expired = (state.status == Cell.SUPPRESSED) & (state.suppression == 0)
    state.status[expired] = Cell.HEALTHY
    state.fuel[burning] = np.maximum(0, state.fuel[burning] - config.fuel_consumption*(.5+state.intensity[burning]))
    exhausted = burning & (state.fuel <= 0)
    state.status[exhausted] = Cell.BURNED
    state.intensity[burning] = np.minimum(1, state.intensity[burning]+.07)
    state.intensity[exhausted] = 0
    state.status[newly] = Cell.BURNING
    state.intensity[newly] = .4
    state.burn_history[newly] = True
