"""Four explainable fleet proposals and a bounded, detached rollout planner."""
from copy import copy, deepcopy
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from aegis.agents.baseline import NoIntervention, TraditionalController
from aegis.agents.firefighter import Operational
from aegis.prediction.horizons import HORIZONS
from aegis.reinforcement.options import ActionOptions
from aegis.simulation.fire_model import ignition_probabilities
from aegis.simulation.state import Cell

STRATEGIES = ('Traditional dispatch', 'Coordinated suppression', 'Risk-prioritized suppression',
              'Mixed suppression / interception', 'Maintain assignments')
ROLLOUT_TICKS = 8
ROLLOUT_SAMPLES = 2
ROLLOUT_BUDGET = 80
DECISION_INTERVAL = 6


@dataclass(frozen=True)
class Order:
    target: tuple | None
    stage: tuple | None
    route: tuple
    status: Operational
    preventative: bool
    eta: int = 0
    horizon: int | None = None
    risk: float | None = None

    @classmethod
    def current(cls, unit):
        return cls(unit.assignment, unit.destination, tuple(unit.path), unit.status, unit.preventative,
                   math.ceil(len(unit.path)/unit.speed))

    def inspection(self):
        return dict(target=self.target, stage=self.stage, route=self.route, status=self.status.value, eta=self.eta,
                    role='intercept' if self.preventative else 'suppress' if self.target else self.status.value,
                    risk=self.risk, horizon=self.horizon)


@dataclass(frozen=True)
class FleetPlan:
    index: int
    orders: tuple[Order, ...]

    def inspection(self):
        return dict(index=self.index, name=STRATEGIES[self.index], objectives=[order.inspection() for order in self.orders])


def forecast_at_arrival(target, eta, forecasts, intercept=False):
    if not forecasts or target is None:
        return None, None
    horizon = next((h for h in HORIZONS if eta <= h), HORIZONS[-1])
    risk = forecasts[horizon]
    row, col = target
    nearby = risk[max(0,row-2):row+3,max(0,col-2):col+3]
    return horizon, float(risk[target] if intercept else nearby.max())


def detached(env):
    branch = copy(env)
    branch.state = deepcopy(env.state)
    branch.weather = copy(env.weather)
    branch.units = deepcopy(env.units)
    branch.events = copy(env.events)
    branch.recording = False
    branch.controller = NoIntervention()
    return branch


def reference_plan(env):
    branch = copy(env)
    branch.units = deepcopy(env.units)
    branch.events = copy(env.events)
    TraditionalController().assign(branch)
    return FleetPlan(0, tuple(Order.current(unit) for unit in branch.units))


def coordinated(env, options, index, forecasts):
    orders = [Order.current(unit) for unit in env.units]
    available = [i for i, unit in enumerate(env.units) if unit.assignment is None and not unit.path
                 and unit.water > 10 and unit.status not in (Operational.REFILLING,Operational.RETURNING)]
    if not available:
        return FleetPlan(index, tuple(orders))
    proposals = {}
    for option in options.options:
        if option is None or option.unit not in available or option.target is None:
            continue
        if option.kind == 'intercept' and index != 3:
            continue
        route = tuple(options.route(option))
        eta = math.ceil(len(route)/env.units[option.unit].speed)
        intercept = option.kind == 'intercept'
        horizon, risk = forecast_at_arrival(option.target, eta, forecasts if index in (2,3) else None, intercept)
        if intercept:
            benefit = 2.8*(risk or 0.)*float(env.state.fuel[option.target])
        else:
            benefit = (.6 + float(env.state.intensity[option.target]))*(1 + 2*(risk or 0.))
        score = benefit/(1 + option.cost*.24)
        if score < .015:
            continue
        order = Order(option.target, option.stage, route, Operational.NAVIGATING, intercept, eta, horizon, risk)
        key = option.unit, option.target
        if key not in proposals or score > proposals[key][0]:
            proposals[key] = score, order
    targets = sorted({target for _,target in proposals})
    scores = np.zeros((len(available), len(targets)+len(available)))
    for i, unit in enumerate(available):
        for j, target in enumerate(targets):
            if (unit,target) in proposals:
                scores[i,j] = proposals[unit,target][0]
    rows, cols = linear_sum_assignment(scores, maximize=True)
    for row,col in zip(rows,cols):
        if scores[row,col] > 0:
            orders[available[row]] = proposals[available[row], targets[col]][1]
    return FleetPlan(index, tuple(orders))


def fleet_candidates(env, forecasts, indices=(0,1,2,3,4)):
    """Share reachability across all proposals. Drop duplicate executable commands."""
    plans = [None]*len(STRATEGIES)
    rejected = {}
    plans[0] = reference_plan(env)
    if any(index in (1,2,3) for index in indices):
        options = ActionOptions(env)
        for index in (1,2,3):
            if index in indices:
                plans[index] = coordinated(env, options, index, forecasts)
    if 4 in indices:
        plans[4] = FleetPlan(4, tuple(Order.current(unit) for unit in env.units))
    seen = set()
    for index,plan in enumerate(plans):
        if plan is None:
            rejected[index] = 'Strategy unavailable in this configuration'
            continue
        signature = tuple((order.target, order.stage, order.route, order.status, order.preventative) for order in plan.orders)
        if signature in seen and len(indices)>2:
            rejected[index] = 'Same executable fleet orders as an earlier candidate'
            plans[index] = None
        seen.add(signature)
    return plans, rejected


def apply_plan(env, plan):
    targets = [order.target for order in plan.orders if order.target is not None]
    if len(targets) != len(set(targets)):
        return False
    accessible = env.state.traversable()
    for unit, order in zip(env.units,plan.orders):
        if order.route != tuple(unit.path) and any(not accessible[waypoint] for waypoint in order.route):
            return False
    for unit, order in zip(env.units,plan.orders):
        unit.assignment, unit.destination, unit.path = order.target,order.stage,list(order.route)
        unit.status, unit.preventative = order.status,order.preventative
    return True


def score_plans(env, plans, budget=ROLLOUT_BUDGET, horizon=ROLLOUT_TICKS, samples=ROLLOUT_SAMPLES, seed_tick=None,
                *, continue_reference=True):
    start_damage = int(env.state.burn_history.sum())
    start_water = sum(unit.water_used for unit in env.units)
    remaining = budget
    reports = {}
    for plan in plans:
        if plan is None or remaining < samples*horizon:
            continue
        damage, water, threat, value = [], [], [], []
        for sample in range(samples):
            branch = detached(env)
            branch.rng = np.random.default_rng(np.random.SeedSequence([env.config.seed, env.time if seed_tick is None else seed_tick, 404, sample]))
            if not apply_plan(branch, plan):
                break
            if plan.index == 0 and continue_reference:
                branch.controller = TraditionalController()
            for _ in range(horizon):
                branch.step()
            damage.append(int(branch.state.burn_history.sum())-start_damage)
            water.append(sum(unit.water_used for unit in branch.units)-start_water)
            threat.append(float(ignition_probabilities(branch.state,branch.weather,branch.config.spread_rate).sum()))
            value.append(damage[-1]+.012*water[-1]+.35*threat[-1])
            remaining -= horizon
        if len(value)==samples:
            reports[plan.index] = dict(horizon=horizon,samples=samples,damage=float(np.mean(damage)),
                                      water=float(np.mean(water)),threat=float(np.mean(threat)),
                                      score=float(np.mean(value)),sample_sd=float(np.std(value)),
                                      sample_scores=value)
    expected = sum(plan is not None for plan in plans)
    if len(reports)!=expected:
        return 0,reports,'Rollout budget exhausted or candidate failed safety check',budget-remaining
    best = min(reports,key=lambda i: (reports[i]['score'],i))
    return best,reports,None,budget-remaining


def fleet_record(env, plans, rejected, selected, metrics, fallback, started, calls=0, probabilities=None):
    inspected = []
    for i,plan in enumerate(plans):
        if plan is None:
            inspected.append(dict(index=i,name=STRATEGIES[i],rejected=rejected[i]))
        else:
            item = plan.inspection()
            item['rollout'] = metrics.get(i)
            if probabilities is not None:
                item['policy_probability'] = float(probabilities[i])
            inspected.append(item)
    return dict(tick=env.time-1, selected=selected, name=STRATEGIES[selected], candidates=inspected,
                fallback=fallback, rollout_ticks=calls, latency_ms=(time.perf_counter()-started)*1000,
                input=dict(fire=int(np.count_nonzero(env.state.status==Cell.BURNING)),
                           affected=int(env.state.burn_history.sum()), wind=env.weather.direction,
                           speed=env.weather.speed, water=[unit.water for unit in env.units]))
