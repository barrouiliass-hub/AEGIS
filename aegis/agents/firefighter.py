from dataclasses import dataclass, field, asdict
from enum import Enum
import numpy as np
from .pathfinding import astar
from aegis.simulation.state import Cell, Terrain
from aegis.simulation.fire_model import suppress


class Operational(str, Enum):
    IDLE = "Idle"
    NAVIGATING = "Navigating"
    SUPPRESSING = "Suppressing"
    RETURNING = "Returning for water"
    REFILLING = "Refilling"
    REPLANNING = "Replanning"


@dataclass
class Firefighter:
    identifier: str
    position: tuple
    speed: float = 1.0
    water: float = 100.
    capacity: float = 100.
    destination: tuple | None = None
    assignment: tuple | None = None
    path: list = field(default_factory=list)
    status: Operational = Operational.IDLE
    water_used: float = 0.
    extinguished: int = 0
    movement_credit: float = 0.
    suppression_actions: int = 0
    preventative: bool = False
    wetted: int = 0
    distance_traveled: int = 0
    discharge_tick: int = -1
    discharge_target: tuple | None = None
    idle_ticks: int = 0
    completed_targets: int = 0

    def snapshot(self):
        data = asdict(self)
        data['status'] = self.status.value
        for key in ('position', 'destination', 'assignment', 'discharge_target'):
            if data[key] is not None:
                data[key] = list(data[key])
        data['path'] = [list(p) for p in data['path']]
        return data

    def plan(self, env, destination):
        route = astar(env.state.traversable(), self.position, destination, env.state.elevation)
        self.destination = destination
        self.path = route or []
        return route is not None

    def refill_route(self, env):
        routes = [(astar(env.state.traversable(), self.position, s, env.state.elevation), s) for s in env.stations]
        reachable = [(p, s) for p, s in routes if p is not None]
        self.assignment = None
        self.preventative = False
        if not reachable:
            self.status = Operational.REPLANNING
            self.path = []
            self.destination = None
            return False
        p, station = min(reachable, key=lambda item: len(item[0]))
        self.path, self.destination, self.status = p, station, Operational.RETURNING
        env.log(f"{self.identifier} returning to water station")
        return True

    def tick(self, env):
        state = env.state
        if self.water <= 10 and self.status not in (Operational.RETURNING, Operational.REFILLING):
            self.refill_route(env)
        if self.status == Operational.REFILLING:
            self.water = min(self.capacity, self.water + 25)
            if self.water >= self.capacity:
                self.status, self.destination = Operational.IDLE, None
                env.log(f"{self.identifier} refilled")
            return
        if self.status == Operational.RETURNING and self.position == self.destination:
            self.status = Operational.REFILLING
            return
        if self.assignment is not None and self.status != Operational.RETURNING:
            target = self.assignment
            cell = state.status[target]
            can_wet = (self.preventative and cell == Cell.HEALTHY and state.terrain[target] == Terrain.FOREST
                       and state.fuel[target] > 0 and self.water >= 8)
            distance = abs(self.position[0]-target[0]) + abs(self.position[1]-target[1])
            if can_wet and distance <= 2:
                state.status[target] = Cell.SUPPRESSED
                state.suppression[target] = 8
                self.water -= 8
                self.water_used += 8
                self.wetted += 1
                self.completed_targets += 1
                self.discharge_tick, self.discharge_target = env.time, target
                self.assignment, self.destination, self.path = None, None, []
                self.preventative = False
                self.status = Operational.SUPPRESSING
                env.log(f'{self.identifier} wetted threatened forest {target}')
                return
            if cell != Cell.BURNING and not can_wet:
                self.assignment, self.destination, self.path = None, None, []
                self.preventative = False
                self.status = Operational.IDLE
            elif cell == Cell.BURNING and distance <= 2:
                self.status = Operational.SUPPRESSING
                amount = min(8., self.water)
                self.water -= amount
                self.water_used += amount
                self.suppression_actions += 1
                self.discharge_tick, self.discharge_target = env.time, target
                if suppress(state, self.assignment, amount*.07):
                    self.extinguished += 1
                    self.completed_targets += 1
                    env.log(f"{self.identifier} extinguished fire at {self.assignment}")
                    self.assignment = None
                    self.destination, self.path = None, []
                    self.preventative = False
                    self.status = Operational.IDLE
                return
        if not self.path:
            if self.assignment is None:
                self.idle_ticks += 1
            if self.status == Operational.REPLANNING:
                self.refill_route(env)
            return
        if not state.traversable()[self.path[0]]:
            env.log(f"{self.identifier} replanning around new hazard")
            if self.destination is None or not self.plan(env, self.destination):
                self.assignment, self.destination = None, None
                self.preventative = False
                self.status = Operational.REPLANNING
                return
        self.movement_credit += self.speed
        while self.movement_credit >= 1 and self.path:
            if not state.traversable()[self.path[0]]:
                break
            self.position = self.path.pop(0)
            self.distance_traveled += 1
            self.movement_credit -= 1
        self.movement_credit = min(self.movement_credit, 1.)
