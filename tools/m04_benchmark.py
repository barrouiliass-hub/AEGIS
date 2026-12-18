"""Matched-terrain foundation, validation, and final evidence for AEGIS 2.0."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from aegis.agents.fleet_controller import FleetController, PLAN_MODES
from aegis.reinforcement.mission import MissionEnv

FOUNDATION = tuple(range(51000,51012))
TRAIN = tuple(range(52000,52032))
VALIDATION = tuple(range(52100,52112))
FINAL = tuple(range(52200,52224))
BASE_MODES = ('none','traditional','standard_v3','predictive_v3')
PRACTICAL = ('traditional','coordinated_v4','risk_v4','mixed_v4','planner_v4')


def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    temp.replace(path)


class Audit:
    def __init__(self, controller, trace=False):
        self.controller=controller
        self.assignments=0
        self.times=[]
        self.traces=[]
        self.trace=trace
        self.inference=[]
        self.fallbacks=[]
        self.last=None
        self.legacy_decisions=[]
        self.legacy_tick=None
        self.strategy_counts=Counter()

    def assign(self, env):
        existing=[u.assignment for u in env.units]
        started=time.perf_counter()
        self.controller.assign(env)
        self.times.append((time.perf_counter()-started)*1000)
        self.assignments+=sum(old != u.assignment and u.assignment is not None for old,u in zip(existing,env.units))
        if env.strategy and env.strategy['tick']!=self.last:
            self.last=env.strategy['tick']
            self.strategy_counts[env.strategy['selected']]+=1
            if env.strategy['policy_ms'] is not None:
                self.inference.append(env.strategy['policy_ms'])
            if env.strategy['fallback']:
                self.fallbacks.append(env.strategy['fallback'])
            if self.trace:
                self.traces.append(deepcopy(env.strategy))
        if env.ai and env.ai['tick']!=self.legacy_tick:
            self.legacy_tick=env.ai['tick']
            self.legacy_decisions.append(env.ai)
            if env.ai.get('inference_ms') is not None:
                self.inference.append(env.ai['inference_ms'])


def run_episode(mode, seed, trace=False, model_override=None, *, continue_reference=True):
    simulator=MissionEnv(strategy='none' if mode=='none' else 'traditional',make_observation=False)
    simulator.reset(seed=seed,options={'terrain_seed':seed})
    env=simulator.env
    if mode in (*PLAN_MODES,'clone_v4','hybrid_v4'):
        env.controller=FleetController(mode,model_override,continue_reference=continue_reference)
    elif mode in ('standard_v3','predictive_v3'):
        from aegis.reinforcement.final_policy import FinalController
        env.controller=FinalController(mode)
    audit=Audit(env.controller,trace)
    env.controller=audit
    started=time.perf_counter()
    while True:
        _,_,terminated,truncated,info=simulator.step(33)
        if terminated or truncated:
            break
    controller=audit.controller
    return dict(mode=mode, terrain_seed=seed, preservation=info['preservation'],fuel_lost=info['fuel_loss'],
                water=info['water'],fire_ticks=info['active_ticks'],extinguished=info['suppression'],wetting=info['wetting'],
                travel=info['travel'],idle_unit_ticks=sum(u.idle_ticks for u in env.units) if mode!='none' else 3*env.time,
                completed=sum(u.completed_targets for u in env.units),assignments=audit.assignments,
                invalid=0 if mode in (*PLAN_MODES,'clone_v4','hybrid_v4','none','traditional') else sum(
                    not item['decoded']['valid'] for item in audit.legacy_decisions),
                fallback=len(audit.fallbacks),fallback_reasons=audit.fallbacks, outcome=info['outcome'],
                strategy_counts=dict(audit.strategy_counts),
                ticks=env.time,rollout_ticks=getattr(controller,'rollout_ticks',0),
                planning_p50_ms=float(np.median(controller.timing)) if getattr(controller,'timing',None) else None,
                dispatch_cost_ms_per_tick=sum(audit.times)/env.time,
                policy_p50_ms=float(np.median(audit.inference)) if audit.inference else None,
                seconds=time.perf_counter()-started,rss_mib=psutil.Process().memory_info().rss/2**20,
                traces=audit.traces if trace else None)


def summarize(rows):
    metrics=('preservation','water','fuel_lost','fire_ticks','extinguished','wetting','travel','idle_unit_ticks','completed',
             'assignments','invalid','fallback','planning_p50_ms','dispatch_cost_ms_per_tick','policy_p50_ms','seconds','rss_mib')
    result={}
    for mode in dict.fromkeys(row['mode'] for row in rows):
        subset=[r for r in rows if r['mode']==mode]
        result[mode]={'episodes':len(subset)}
        for key in metrics:
            values=[r[key] for r in subset if r[key] is not None]
            result[mode][key]={'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1)) if len(values)>1 else 0.} if values else None
    return result


def paired(rows, baseline, candidate):
    left={row['terrain_seed']:row['preservation'] for row in rows if row['mode']==baseline}
    right={row['terrain_seed']:row['preservation'] for row in rows if row['mode']==candidate}
    if set(left)!=set(right) or not left:
        raise ValueError('Paired bootstrap requires one common terrain set')
    differences=np.array([right[seed]-left[seed] for seed in sorted(left)])
    sampled=np.random.default_rng(854).choice(differences,(5000,len(differences)),replace=True)
    return dict(mean=float(differences.mean()),interval_95=np.quantile(sampled.mean(axis=1),[.025,.975]).tolist(),
                terrain_count=len(left),bootstrap_draws=5000)


def audit_execution():
    from sb3_contrib import MaskablePPO
    import torch

    torch.set_num_threads(1)
    reference=json.loads(Path('experiments/m04b/final.json').read_text(encoding='utf-8'))
    modes=('clone_v4','hybrid_v4')
    expected={(row['mode'],row['terrain_seed']):row['preservation'] for row in reference['episodes']}
    results={}
    for mode in modes:
        counts=Counter()
        fallback=matches=0
        for seed in reference['terrains']:
            row=run_episode(mode,seed)
            if row['preservation']!=expected[mode,seed]:
                raise ValueError(f'Reserved outcome changed for {mode} on terrain {seed}')
            matches+=1
            counts.update(row['strategy_counts'])
            fallback+=row['fallback']
        results[mode]=dict(choices=dict(counts),fallbacks=fallback,matched_prior_outcomes=matches)
    for seed in (71,137):
        source=Path(f'models/m04b/seed-{seed}')
        clone=MaskablePPO.load(source/'clone.zip',device='cpu')
        fine_tuned=MaskablePPO.load(source/'ppo-1536.zip',device='cpu')
        difference=torch.linalg.vector_norm(fine_tuned.policy.action_net.weight-clone.policy.action_net.weight)
        results[str(seed)]={'actor_weight_l2_change':float(difference.detach())}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--foundation',action='store_true')
    parser.add_argument('--continuation',action='store_true')
    parser.add_argument('--audit',action='store_true',help='Replay the two final learned policies without changing archived evidence')
    args=parser.parse_args()
    if args.audit:
        print(json.dumps(audit_execution(),indent=2))
        return
    if args.foundation:
        path=Path('experiments/m04a/foundation-continuation.json' if args.continuation else 'experiments/m04a/foundation.json')
        modes=('traditional','planner_v4') if args.continuation else ('none','traditional',*PLAN_MODES)
        terrains=FOUNDATION
    else:
        import torch
        torch.set_num_threads(1)
        path=Path('experiments/m04b/final.json')
        modes=(*BASE_MODES,*PLAN_MODES,'clone_v4','hybrid_v4')
        terrains=FINAL
        if not Path('experiments/m04b/frozen-selection.json').exists():
            raise RuntimeError('Freeze validation selection before opening the final reserve')
    if path.exists():raise FileExistsError(f'Preserve {path}; use a fresh trial directory for another experiment')
    rows=[]
    for mode in modes:
        rows.extend(run_episode(mode,seed,trace=(mode=='planner_v4' and seed==terrains[0]),
                                continue_reference=not args.foundation or args.continuation) for seed in terrains)
        print(mode,round(float(np.mean([r['preservation'] for r in rows if r['mode']==mode])),5),flush=True)
    summary=summarize(rows)
    save_json(path,dict(terrains=list(terrains),episodes=rows,summary=summary,
                       against_traditional={mode:paired(rows,'traditional',mode) for mode in modes if mode!='traditional'}))


if __name__=='__main__':main()
