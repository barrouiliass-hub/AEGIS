import numpy as np
from aegis.simulation.state import Cell, Terrain


def measure(env):
    s = env.state
    forest = s.terrain == Terrain.FOREST
    total = int(forest.sum())
    return {'step': env.time, 'burning': int(np.count_nonzero(s.status == Cell.BURNING)),
            'burned': int(np.count_nonzero(s.status == Cell.BURNED)),
            'affected': int(s.burn_history.sum()),
            'undamaged_percent': round(100*int(np.count_nonzero(forest & ~s.burn_history))/max(1,total), 2),
            'water_used': sum(u.water_used for u in env.units),
            'distance_traveled': sum(u.distance_traveled for u in env.units),
            'preventive_wetting': sum(u.wetted for u in env.units),
            'extinguished': sum(u.extinguished for u in env.units),
            'suppression_actions': sum(u.suppression_actions for u in env.units)}
