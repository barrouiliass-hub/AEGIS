"""Versioned operational controllers and the shared hybrid observation."""
import time
import math
from collections import deque
import numpy as np

from aegis.agents.baseline import TraditionalController
from aegis.agents.fleet import (DECISION_INTERVAL, STRATEGIES, Order, apply_plan, fleet_candidates,
                                fleet_record, score_plans)
from aegis.prediction.horizons import ForecastFamily
from aegis.reinforcement.mission import mission_ledger
from aegis.simulation.state import Cell

PLAN_MODES = {'reference_v4':0,'coordinated_v4':1,'risk_v4':2,'mixed_v4':3,'planner_v4':None}
OBSERVATION_SCHEMA = 'aegis-fleet-observation-v1-64'
ACTION_SCHEMA = 'aegis-fleet-candidate-v2-5'
OBSERVATION_SIZE = 64


def strategy_observation(env, plans, forecast):
    state = env.state
    angle = math.radians(env.weather.direction)
    features = [np.count_nonzero(state.status==Cell.BURNING)/state.status.size,
                state.burn_history.mean(),state.fuel.mean(),state.moisture.mean(),
                env.weather.speed/20,(math.sin(angle)+1)/2,(math.cos(angle)+1)/2]
    for hz in (5,15,30):
        risk = forecast[hz]
        features.extend([risk.mean(),risk.max(),np.mean(risk>=.2)])
    for unit in env.units:
        row,col = unit.position
        features.extend([row/(state.size-1),col/(state.size-1),unit.water/unit.capacity,
                         float(unit.assignment is not None),min(1,len(unit.path)/(2*state.size)),float(unit.preventative)])
    for plan in plans:
        if plan is None:
            features.extend([0]*6)
            continue
        changed = [order for order,unit in zip(plan.orders,env.units)
                   if order.target is not None and unit.assignment != order.target]
        features.extend([1,len(changed)/3,sum(o.preventative for o in changed)/3,
                         sum(o.eta for o in changed)/(3*2*state.size),
                         sum(o.risk or 0 for o in changed)/3,
                         max((o.risk or 0 for o in changed),default=0)])
    result = np.clip(np.asarray(features,dtype=np.float32),0,1)
    if result.shape!=(OBSERVATION_SIZE,) or not np.isfinite(result).all():
        raise ValueError('Unexpected strategy observation')
    return result


def choose_cached(env, plans, rejected, selected, rollouts, reason, started, prior, calls=0, probabilities=None):
    if plans[selected] is None or not apply_plan(env,plans[selected]):
        selected=0
        reason='Proposed fleet orders no longer pass safety checks'
        if not apply_plan(env,plans[0]):
            reason='Reference orders also failed safety checks; kept current safe operations'
    record = fleet_record(env,plans,rejected,selected,rollouts,reason,started,calls,probabilities)
    record['executed'] = [Order.current(unit).inspection() for unit in env.units]
    if prior is not None:
        previous, before = prior
        after = mission_ledger(env)
        record['previous_interval'] = dict(selected=previous['name'],tick=previous['tick'],
                new_damage=after['damage']-before['damage'],water=after['water']-before['water'],
                suppression=after['suppression']-before['suppression'],wetting=after['wetting']-before['wetting'],
                travel=after['distance']-before['distance'])
    env.strategy = record
    return record


class FleetController:
    def __init__(self, mode, policy=None, *, continue_reference=True):
        self.mode = mode
        self.continue_reference = continue_reference
        if mode not in PLAN_MODES and mode not in ('hybrid_v4','clone_v4'):
            raise ValueError(f'Unknown fleet controller: {mode}')
        self.fixed = PLAN_MODES.get(mode)
        self.forecast = ForecastFamily() if self.fixed not in (0,1) else None
        self.last_tick = -DECISION_INTERVAL
        self.previous = None
        self.decisions = self.fallbacks = self.assignments = 0
        self.timing = deque(maxlen=512)
        self.rollout_ticks = 0
        self.model = None
        self.reference = TraditionalController()
        self.last_selected = None
        if mode in ('hybrid_v4','clone_v4'):
            from aegis.reinforcement.hybrid import load_policy
            self.model, self.metadata = policy if policy is not None else load_policy(mode,self.forecast.digests)

    def assign(self, env):
        tick = env.time-1
        if tick-self.last_tick < DECISION_INTERVAL:
            if self.continue_reference and self.fixed is None and self.last_selected == 0:
                self.reference.assign(env)
            return
        started = time.perf_counter()
        forecasts = self.forecast.all(env) if self.forecast else {}
        indices = (0,1,2,3,4) if self.fixed is None else tuple(dict.fromkeys((0,self.fixed)))
        plans, rejected = fleet_candidates(env,forecasts,indices)
        before = mission_ledger(env)
        assignments = [u.assignment for u in env.units]
        sampled, fallback, calls, probabilities = {}, None, 0, None
        inference_ms = None
        if self.model is not None:
            from aegis.reinforcement.hybrid import policy_output
            model_started = time.perf_counter()
            probabilities = policy_output(self.model,strategy_observation(env,plans,forecasts),
                                          np.array([plan is not None for plan in plans]))
            inference_ms = (time.perf_counter()-model_started)*1000
            if probabilities is None:
                selected, fallback = 0,'The policy returned invalid scores'
            else:
                selected = int(np.argmax(probabilities))
        elif self.fixed is None:
            selected,sampled,fallback,calls = score_plans(env,plans,continue_reference=self.continue_reference)
        else:
            selected = self.fixed
        record = choose_cached(env,plans,rejected,selected,sampled,fallback,started,self.previous,calls,probabilities)
        record['mode'] = self.mode
        record['policy_ms'] = inference_ms
        record['model'] = self.metadata['file'] if self.model is not None else None
        self.fallbacks += int(record['fallback'] is not None)
        self.assignments += sum(u.assignment is not None and u.assignment != a for u,a in zip(env.units,assignments))
        self.rollout_ticks += calls
        self.decisions += 1
        self.timing.append(record['latency_ms'])
        self.previous = record, before
        self.last_tick = tick
        self.last_selected = record['selected']
