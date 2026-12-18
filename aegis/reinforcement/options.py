"""One graph search for executable, prediction-independent strategic options."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_cdt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from aegis.agents.firefighter import Operational
from aegis.simulation.state import Cell, Terrain
from .observation import observation, OBS_SIZE

ACTION_COUNT = 61
ACTION_SCHEMA = 'm03-actions-v2-61'
FEATURE_COUNT = OBS_SIZE + ACTION_COUNT + 3 * 54 + 18
FEATURE_SCHEMA = f'm03-observation-v2-{FEATURE_COUNT}'
STAGING = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if abs(dr) + abs(dc) <= 2]


@dataclass(frozen=True)
class Objective:
    kind: str
    unit: int | None = None
    sector: int | None = None
    target: tuple | None = None
    stage: tuple | None = None
    cost: float = 0.0


@lru_cache(maxsize=8)
def grid_geometry(size):
    cells = np.arange(size * size).reshape(size, size)
    row, col = np.indices(cells.shape)
    a = np.concatenate([cells[:-1].ravel(), cells[:, :-1].ravel()])
    b = np.concatenate([cells[1:].ravel(), cells[:, 1:].ravel()])
    starts, ends = np.r_[a, b], np.r_[b, a]
    edges = np.linspace(0, size, 4, dtype=int)
    sectors = np.searchsorted(edges[1:-1], row) * 3 + np.searchsorted(edges[1:-1], col)
    sector_cells = tuple(np.flatnonzero(sectors.ravel() == i) for i in range(9))
    stages = []
    for dr, dc in STAGING:
        r, c = row + dr, col + dc
        stages.append(np.where((r >= 0) & (r < size) & (c >= 0) & (c < size), r * size + c, size * size))
    return starts, ends, sector_cells, np.stack(stages, axis=-1).reshape(size * size, -1)


class ActionOptions:
    def __init__(self, env):
        state = env.state
        self.size = size = state.size
        self.options = [None] * ACTION_COUNT
        self.options[33] = Objective('maintain')
        self.starts = np.array([u.position[0] * size + u.position[1] for u in env.units])
        start, end, sectors, stage_ids = grid_geometry(size)
        accessible = state.traversable().ravel()
        valid = accessible[end] & (accessible[start] | np.isin(start, self.starts))
        heights = state.elevation.ravel()
        costs = 1 + .15 * np.abs(heights[start[valid]] - heights[end[valid]])
        graph = csr_matrix((costs, (start[valid], end[valid])), shape=(size**2, size**2))
        distance, self.parents = dijkstra(graph, indices=self.starts, return_predecessors=True)
        stage_costs = np.pad(distance, ((0, 0), (0, 1)), constant_values=np.inf)[:, stage_ids]
        choice = np.argmin(stage_costs, axis=-1)
        stage_cost = np.min(stage_costs, axis=-1)
        burning = state.status == Cell.BURNING
        front_range = distance_transform_cdt(~burning, metric='chessboard') if burning.any() else np.full(burning.shape, 99)
        healthy = (state.status == Cell.HEALTHY) & (state.terrain == Terrain.FOREST) & (state.fuel > 0)
        protect = healthy & (front_range > 0) & (front_range <= 3)
        # Local operational ranking compares current intensity/front proximity and route cost.
        active_score = .35 + state.intensity.ravel()
        protect_score = (state.fuel * state.density * (1 - state.moisture) / np.maximum(front_range, 1)).ravel()
        flat_active, flat_protect = burning.ravel(), protect.ravel()
        station_ids = np.array([r * size + c for r, c in env.stations])
        for i, unit in enumerate(env.units):
            if unit.status in (Operational.RETURNING, Operational.REFILLING) or unit.water <= 10:
                continue
            if unit.water <= .65 * unit.capacity:
                station = int(station_ids[np.argmin(distance[i, station_ids])])
                if np.isfinite(distance[i, station]):
                    self.options[27+i] = Objective('refill', i, stage=divmod(station, size), cost=float(distance[i, station]))
            if unit.assignment is not None or unit.path:
                self.options[30+i] = Objective('hold', i)
            blocked_targets = [u.assignment[0] * size + u.assignment[1] for u in env.units if u.assignment is not None]
            allowed = np.isfinite(stage_cost[i])
            allowed[blocked_targets] = False  # includes redundant re-issue of own exact objective
            for kind, offset, mask, score in (('suppress', 0, flat_active, active_score),
                                               ('intercept', 34, flat_protect, protect_score)):
                for sector, ids in enumerate(sectors):
                    candidates = ids[allowed[ids] & mask[ids]]
                    if not len(candidates):
                        continue
                    target = int(candidates[np.argmax(score[candidates] / (1 + stage_cost[i, candidates]))])
                    stage = int(stage_ids[target, choice[i, target]])
                    self.options[offset+i*9+sector] = Objective(kind, i, sector, divmod(target, size),
                                                                  divmod(stage, size), float(stage_cost[i, target]))
        self.mask = np.array([option is not None for option in self.options], dtype=bool)

    def route(self, option):
        node = option.stage[0] * self.size + option.stage[1]
        route = []
        while node != self.starts[option.unit]:
            route.append(divmod(node, self.size))
            node = int(self.parents[option.unit, node])
            if node < 0:
                raise RuntimeError('An executable option has no route')
        return route[::-1]

    def apply(self, env, action):
        option = self.options[action]
        if option is None:
            return {'action': int(action), 'command': 'unavailable', 'vehicle': None, 'sector': None,
                    'valid': False, 'reassignment': 0, 'reason': 'No feasible objective'}
        diagnostic = {'action': int(action), 'command': option.kind, 'vehicle': option.unit, 'sector': option.sector,
                      'target': option.target, 'stage': option.stage, 'valid': True, 'reassignment': 0, 'route_cost': option.cost}
        if option.unit is None:
            return diagnostic
        unit = env.units[option.unit]
        diagnostic['reassignment'] = int(unit.assignment is not None and unit.assignment != option.target)
        unit.assignment = option.target
        unit.destination = option.stage
        unit.preventative = option.kind == 'intercept'
        unit.path = self.route(option) if option.stage else []
        unit.status = {'hold': Operational.IDLE, 'refill': Operational.RETURNING}.get(option.kind, Operational.NAVIGATING)
        env.log(f'{unit.identifier} {option.kind}' + (f' at {option.target}' if option.target else ''))
        return diagnostic


def observe(env, options, risk=None, clock=None, max_ticks=300):
    base = observation(env, risk, max_ticks=max_ticks, current_tick=clock)
    sector_risk = []
    for ids in grid_geometry(env.state.size)[2]:
        values = risk.ravel()[ids] if risk is not None else np.zeros(len(ids))
        sector_risk.extend((min(1, float(values.sum()) / 16), float(np.mean(values >= .2))))
    objectives = []
    for index in [*range(27), *range(34,61)]:
        option = options.options[index]
        if option is None:
            objectives.extend((0, 0, 0))
        else:
            severity = env.state.intensity[option.target] if option.kind == 'suppress' else env.state.fuel[option.target]
            local_risk = 0.
            if risk is not None:
                row, col = option.target
                local_risk = float(np.max(risk[max(0,row-1):row+2, max(0,col-1):col+2]))
            objectives.extend((1 / (1 + option.cost / 8), severity, local_risk))
    return np.asarray(np.concatenate((base, options.mask, objectives, sector_risk)), dtype=np.float32)
