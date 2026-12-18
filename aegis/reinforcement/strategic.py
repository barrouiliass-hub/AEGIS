"""Safe 34-action execution; no learned decision is replaced by greedy allocation."""
import numpy as np
from aegis.agents.firefighter import Operational
from aegis.agents.pathfinding import astar
from aegis.simulation.state import Cell
from .interfaces import decode_action


def sector_slices(size):
    edges=np.linspace(0,size,4,dtype=int)
    return [(slice(edges[r],edges[r+1]),slice(edges[c],edges[c+1])) for r in range(3) for c in range(3)]


def sector_of(pos,size):
    for i,sl in enumerate(sector_slices(size)):
        if sl[0].start<=pos[0]<sl[0].stop and sl[1].start<=pos[1]<sl[1].stop:return i
    return -1


def execute(env,action):
    kind,index,sector=decode_action(int(action))
    diagnostic={'action':int(action),'command':kind,'vehicle':index,'sector':sector,'valid':True,'reassignment':0}
    if kind=='maintain':return diagnostic
    unit=env.units[index]
    if unit.status in (Operational.RETURNING,Operational.REFILLING) or unit.water<=10:
        diagnostic.update(valid=False,reason='mandatory water operation');return diagnostic
    if kind=='refill':
        diagnostic['valid']=unit.refill_route(env)
        return diagnostic
    if kind=='hold':
        unit.assignment=unit.destination=None;unit.path=[];unit.status=Operational.IDLE
        return diagnostic
    sl=sector_slices(env.state.size)[sector]
    targets=np.argwhere(env.state.status[sl]==Cell.BURNING)
    targets=[(int(p[0]+sl[0].start),int(p[1]+sl[1].start)) for p in targets]
    reserved={u.assignment for u in env.units if u is not unit and u.assignment is not None}
    targets=[p for p in targets if p not in reserved]
    targets.sort(key=lambda p:(abs(p[0]-unit.position[0])+abs(p[1]-unit.position[1]))/(.5+env.state.intensity[p]))
    accessible=env.state.traversable()
    for target in targets[:12]:
        if unit.assignment==target:return diagnostic
        candidates=[]
        for dr,dc in ((-1,0),(0,-1),(0,1),(1,0),(-2,0),(0,-2),(0,2),(2,0)):
            p=target[0]+dr,target[1]+dc
            if 0<=p[0]<env.state.size and 0<=p[1]<env.state.size and accessible[p]:candidates.append(p)
        candidates.sort(key=lambda p:abs(p[0]-unit.position[0])+abs(p[1]-unit.position[1]))
        for p in candidates:
            path=astar(accessible,unit.position,p,env.state.elevation)
            if path is not None:
                diagnostic['reassignment']=int(unit.assignment is not None and unit.assignment!=target)
                unit.assignment,unit.destination,unit.path=target,p,path
                unit.status=Operational.NAVIGATING
                env.log(f'Policy action {action}: {unit.identifier} sector {sector}, target {target}')
                return diagnostic
    diagnostic.update(valid=False,reason='no unreserved reachable fire in sector')
    return diagnostic
