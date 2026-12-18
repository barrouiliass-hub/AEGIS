import numpy as np
from .firefighter import Operational
from .pathfinding import astar
from aegis.simulation.state import Cell


class NoIntervention:
    def assign(self, environment):
        pass


class TraditionalController:
    """Greedy intensity/distance allocation with reachable staging cells and reservations."""
    def assign(self, env):
        fires = [tuple(map(int, p)) for p in np.argwhere(env.state.status == Cell.BURNING)]
        reserved = {u.assignment for u in env.units if u.assignment is not None}
        accessible = env.state.traversable()
        for unit in env.units:
            if unit.assignment is not None or unit.status in (Operational.RETURNING, Operational.REFILLING):
                continue
            if unit.water <= 10:
                unit.refill_route(env)
                continue
            candidates = sorted((p for p in fires if p not in reserved),
                                key=lambda p: (abs(p[0]-unit.position[0])+abs(p[1]-unit.position[1])) / (.5+env.state.intensity[p]))
            # Limit candidate searches, not navigation validity; keeps CPU load bounded.
            for target in candidates[:24]:
                staging = []
                for dr, dc in ((-1,0),(0,-1),(0,1),(1,0),(-2,0),(0,-2),(0,2),(2,0)):
                    p = target[0]+dr, target[1]+dc
                    if 0 <= p[0] < env.state.size and 0 <= p[1] < env.state.size and accessible[p]:
                        staging.append(p)
                staging.sort(key=lambda p: abs(p[0]-unit.position[0])+abs(p[1]-unit.position[1]))
                for p in staging:
                    path = astar(accessible, unit.position, p, env.state.elevation)
                    if path is not None:
                        unit.assignment, unit.destination, unit.path = target, p, path
                        unit.status = Operational.NAVIGATING
                        reserved.add(target)
                        env.log(f"{unit.identifier} assigned fire {target}")
                        break
                if unit.assignment is not None:
                    break
