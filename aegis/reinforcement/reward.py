import numpy as np
from aegis.simulation.state import Terrain


def ledger(env):
    return {'affected':int(env.state.burn_history.sum()),'fuel':float(env.state.fuel.sum()),
            'water':sum(u.water_used for u in env.units),'positions':[u.position for u in env.units]}


def reward_components(env,before,diagnostic,terminal=False):
    forest=max(1,int(np.count_nonzero(env.state.terrain==Terrain.FOREST)))
    after=ledger(env)
    damage=max(0,after['affected']-before['affected'])
    fuel=max(0,before['fuel']-after['fuel'])
    travel=sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip(before['positions'],after['positions']))
    # Separate initial ignition damage and subsequent fuel destruction; explicit small second weight.
    parts={'damage':-100*damage/forest,'fuel':-5*fuel/forest,
           'water':-.0002*max(0,after['water']-before['water']),'travel':-.0001*travel,
           'invalid':-.02*int(not diagnostic.get('valid',True)),
           'reassignment':-.005*diagnostic.get('reassignment',0),
           'terminal':5*(1-after['affected']/forest) if terminal else 0.}
    return parts
