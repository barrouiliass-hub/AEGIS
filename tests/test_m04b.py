import copy
import json
from pathlib import Path

import numpy as np
import pytest

from aegis.agents.fleet import FleetPlan, Order, apply_plan, fleet_candidates, score_plans, ROLLOUT_BUDGET
from aegis.agents.fleet_controller import OBSERVATION_SIZE, choose_cached
from aegis.config import Config
from aegis.prediction.horizons import ForecastFamily, HORIZONS
from aegis.prediction.features import eligible
from aegis.reinforcement.hybrid import StrategyEnv, load_policy, policy_output
from aegis.simulation.environment import Environment
from tools.m04_benchmark import FINAL, TRAIN, VALIDATION, FOUNDATION, paired
from tools.m04_forecasts import SPLITS, labels


def test_fresh_terrain_partitions_do_not_overlap():
    from aegis.reinforcement.mission import FINAL_TERRAINS
    parts=[FINAL,TRAIN,VALIDATION,FOUNDATION,FINAL_TERRAINS,*SPLITS.values()]
    assert len(set.union(*(set(part) for part in parts)))==sum(map(len,parts))


def test_multihorizon_counterfactual_labels_and_masks():
    env=Environment(Config(seed=81),recording=False)
    snapshot=env.snapshot(); rng=copy.deepcopy(env.rng.bit_generator.state)
    outcomes=labels(env,19)
    assert np.all(outcomes[5]<=outcomes[15]) and np.all(outcomes[15]<=outcomes[30])
    model=ForecastFamily()
    for horizon in HORIZONS:
        result=model.predict(env,horizon)
        assert result.shape==env.state.status.shape
        assert np.all((0<=result)&(result<=1)) and np.all(result[~eligible(env.state)]==0)
        result[:]=.99
        assert np.all(model.predict(env,horizon)[~eligible(env.state)]==0)
    assert env.snapshot()==snapshot and env.rng.bit_generator.state==rng


def test_joint_plans_and_bounded_rollout_leave_live_state_unchanged():
    env=Environment(Config(seed=42),recording=False)
    before=env.snapshot();rng=copy.deepcopy(env.rng.bit_generator.state)
    forecasts=ForecastFamily().all(env)
    plans,rejected=fleet_candidates(env,forecasts)
    assert plans[0] and all(i in rejected for i,plan in enumerate(plans) if plan is None)
    for plan in plans:
        if plan:
            clone=copy.deepcopy(env)
            assert apply_plan(clone,plan)
            targets=[unit.assignment for unit in clone.units if unit.assignment]
            assert len(targets)==len(set(targets))
    selected,details,reason,consumed=score_plans(env,plans)
    assert reason is None and selected in details and consumed<=ROLLOUT_BUDGET
    for report in details.values():assert report['samples']==2 and len(report['sample_scores'])==2
    assert score_plans(env,plans)==(selected,details,reason,consumed)
    assert env.snapshot()==before and env.rng.bit_generator.state==rng
    chosen,metrics,cause,elapsed=score_plans(env,plans,budget=0)
    assert chosen==0 and metrics=={} and cause and elapsed==0


def test_records_contain_genuine_candidates_and_are_detached():
    env=Environment(Config(mode='planner_v4'))
    for _ in range(8):env.step()
    data=env.snapshot()
    decision=data['strategy']
    assert decision['previous_interval']['tick']==0
    assert decision['candidates'][decision['selected']]['rollout']['samples']==2
    decision['candidates'].clear()
    assert env.strategy['candidates'] and env.recorder.get(-1)['strategy']['candidates']


def test_unavailable_policy_order_executes_reference_and_records_fallback():
    import time
    env=Environment(Config(seed=42),recording=False)
    plans,rejected=fleet_candidates(env,{})
    order=Order.current(env.units[0])
    from dataclasses import replace
    duplicate=replace(order,target=(13,13))
    plans[1]=FleetPlan(1,(duplicate,duplicate,duplicate))
    record=choose_cached(env,plans,rejected,1,{},None,time.perf_counter(),None)
    assert record['selected']==0 and record['fallback']
    assert [order['target'] for order in record['executed']]==[unit.assignment for unit in env.units]


def test_strategy_gym_masks_and_expert_updates():
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_checker import check_env
    from tools.m04_learn import fit_clone

    torch.set_num_threads(1)
    env=StrategyEnv(TRAIN[:2],max_ticks=12)
    check_env(env)
    x,mask,y=[],[],[]
    for seed in TRAIN[:2]:
        obs,_=env.reset(seed=seed,options={'terrain_seed':seed})
        for _ in range(2):
            selected,reports,calls=env.expert()
            x.append(obs);mask.append(env.action_masks());y.append(selected)
            assert mask[-1][selected] and selected in reports and calls<=ROLLOUT_BUDGET
            obs,*_=env.step(selected)
    train=(np.asarray(x),np.asarray(mask),np.asarray(y))
    model=MaskablePPO('MlpPolicy',env,n_steps=16,batch_size=8,n_epochs=2,seed=7,device='cpu')
    previous=copy.deepcopy(model.policy.state_dict())
    fit_clone(model,tuple(rows[:2] for rows in train),tuple(rows[2:] for rows in train),7,epochs=2)
    assert any(not torch.equal(previous[k],p) for k,p in model.policy.state_dict().items())
    previous=copy.deepcopy(model.policy.state_dict())
    model.learn(32)
    assert any(not torch.equal(previous[k],p) for k,p in model.policy.state_dict().items())
    obs,_=env.reset(seed=91); mask=env.action_masks()
    assert obs.shape==(OBSERVATION_SIZE,)
    values=policy_output(model,obs,mask)
    assert values is not None and np.all(values[~mask]==0)


def test_version_gate_and_paired_difference(tmp_path):
    root=tmp_path
    (root/'deployment.json').write_text(json.dumps({'hybrid_v4':{'file':'x.zip','action_schema':'wrong',
                                   'observation_schema':'wrong','forecast_sha256':{}}}))
    with pytest.raises(ValueError,match='schema or predictor mismatch'):
        load_policy('hybrid_v4',ForecastFamily().digests,root)
    rows=[dict(mode=key,terrain_seed=seed,preservation=i+.02*(key=='b'))
          for key in ('a','b') for seed,i in [(1,.4),(2,.9)]]
    assert paired(rows,'a','b')['interval_95']==pytest.approx([.02,.02])
