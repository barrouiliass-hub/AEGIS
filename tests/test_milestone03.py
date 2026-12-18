import copy
import json

import numpy as np
import pytest

from aegis.config import Config
from aegis.evaluation.benchmark_artifact import load_benchmark
from aegis.reinforcement.mission import (FINAL_TERRAINS, TRAIN_TERRAINS, VALIDATION_TERRAINS,
                                        GAMMA, MissionEnv, mission_reward)
from aegis.reinforcement.options import ACTION_COUNT, FEATURE_COUNT, ActionOptions, observe
from aegis.simulation.environment import Environment
from aegis.simulation.fire_model import ignition_probabilities
from aegis.simulation.presets import PRESETS, configure_preset
from aegis.simulation.state import Cell
from tools.m03_benchmark import paired_summary


def test_mask_and_route_share_the_same_snapshot():
    wrapper=MissionEnv()
    wrapper.reset(seed=5)
    initial=wrapper.env
    options=ActionOptions(initial)
    assert options.mask.shape==(ACTION_COUNT,) and options.mask[33]
    assert options.mask[:27].any() and options.mask[34:].any()
    for action in np.flatnonzero(options.mask):
        candidate=copy.deepcopy(initial)
        result=options.apply(candidate,int(action))
        assert result['valid']
        if result['stage']:
            unit=candidate.units[result['vehicle']]
            assert all(initial.state.traversable()[cell] for cell in unit.path)
            assert unit.path[-1] == unit.destination if unit.path else unit.position==unit.destination
        if result['target']:
            assert not any(u.assignment==result['target'] for j,u in enumerate(candidate.units) if j!=result['vehicle'])
    unavailable=int(np.flatnonzero(~options.mask)[0])
    before=initial.snapshot()
    assert not options.apply(initial,unavailable)['valid']
    assert initial.snapshot()==before


def test_interception_spends_water_reduces_hazard_and_does_not_mark_damage():
    env=Environment(Config(),recording=False)
    unit=env.units[0]
    unit.position=(14,14)
    target=(14,13)
    before=ignition_probabilities(env.state,env.weather,env.config.spread_rate)[target]
    assert before>0 and env.state.status[target]==Cell.HEALTHY
    unit.assignment=target
    unit.preventative=True
    unit.tick(env)
    assert unit.water==92 and unit.wetted==1 and unit.discharge_target==target
    assert env.state.status[target]==Cell.SUPPRESSED and not env.state.burn_history[target]
    assert ignition_probabilities(env.state,env.weather,env.config.spread_rate)[target]==0


def test_forecast_information_is_confined_to_explicit_observation_fields():
    wrapper=MissionEnv()
    baseline,_=wrapper.reset(seed=31)
    env=wrapper.env
    options=wrapper.options
    risk=np.full(env.state.status.shape,.7)
    forecast=observe(env,options,risk)
    assert baseline.shape==(FEATURE_COUNT,) and wrapper.observation_space.contains(forecast)
    allowed={i*10+k for i in range(9) for k in (8,9)}
    allowed.update(143+ACTION_COUNT+3*i+2 for i in range(54))
    allowed.update(range(FEATURE_COUNT-18,FEATURE_COUNT))
    difference=set(np.flatnonzero(forecast != baseline))
    assert difference and difference.issubset(allowed)
    assert np.array_equal(ActionOptions(env).mask,options.mask)


def test_reward_potential_telescopes_and_water_has_no_positive_bonus():
    before=dict(damage=2,fuel=50.,water=0.,distance=0)
    after=dict(before,water=8.,distance=2)
    command={'valid':True,'reassignment':0}
    first=mission_reward(before,after,100,command,-.5,-.4,False)
    last=mission_reward(after,after,100,command,-.4,0.,True)
    assert first['water']<0 and first['travel']<0
    assert first['threat']+GAMMA*last['threat']==pytest.approx(.5)
    exhausted=mission_reward(before,dict(after,damage=100),100,command,-.5,-1.,True)
    assert exhausted['preservation']==0 and sum(exhausted.values())<0


def test_curriculum_and_paired_fire_draws():
    assert not (set(TRAIN_TERRAINS)&set(VALIDATION_TERRAINS) or set(TRAIN_TERRAINS)&set(FINAL_TERRAINS)
                or set(VALIDATION_TERRAINS)&set(FINAL_TERRAINS))
    early=MissionEnv(curriculum=1,max_ticks=5)
    early.reset(seed=4)
    assert np.count_nonzero(early.env.state.status==Cell.BURNING)==1
    early.step(33)
    early.reset(seed=4)
    assert np.count_nonzero(early.env.state.status==Cell.BURNING)==3
    left,right=MissionEnv(strategy='none',make_observation=False),MissionEnv()
    for env in (left,right):
        env.reset(seed=4,options={'terrain_seed':43000})
    assert np.array_equal(left.env.state.elevation,right.env.state.elevation)
    left.step(33)
    right.step(int(np.flatnonzero(right.options.mask[:27])[0]))
    assert left.env.rng.bit_generator.state==right.env.rng.bit_generator.state


def test_presets_are_repeatable_and_have_real_resources():
    for key,preset in PRESETS.items():
        config=configure_preset(Config(),key)
        a,b=Environment(config),Environment(config)
        assert a.snapshot()==b.snapshot()
        assert all(u.water==preset.water and u.capacity==preset.water for u in a.units)
        assert a.weather.speed==preset.wind_speed
        assert a.state.burn_history.sum()>=1
    assert Environment(configure_preset(Config(),'multiple')).state.burn_history.sum()>=4


def test_crossed_paired_interval_and_artifact_validation(tmp_path):
    standard=np.array([[.4,.5,.6],[.55,.61,.70]])
    paired=paired_summary(standard,standard+.02)
    assert paired['mean']==pytest.approx(.02)
    assert paired['interval_95']==pytest.approx([.02,.02])
    fixture=tmp_path/'benchmark.json'
    base={'preservation':{'mean':.60},'episodes':2}
    summary={mode:base.copy() for mode in ('none','traditional','random_all','random_feasible','standard','predictive')}
    fixture.write_text(json.dumps({'summary':summary,'paired_predictive_minus_standard':paired}))
    assert load_benchmark(fixture)['paired_predictive_minus_standard']['terrains']==3
    summary['standard']={'preservation':{'mean':2},'episodes':2}
    fixture.write_text(json.dumps({'summary':summary,'paired_predictive_minus_standard':paired}))
    with pytest.raises(ValueError,match='Invalid benchmark'):
        load_benchmark(fixture)


def test_masked_ppo_parameters_reload_and_inference(tmp_path):
    import torch
    from gymnasium.utils.env_checker import check_env
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_checker import check_env as sb3_check

    torch.set_num_threads(1)
    env=MissionEnv(max_ticks=18,terrain_seeds=(41000,41001))
    check_env(env,skip_render_check=True)
    sb3_check(env)
    model=MaskablePPO('MlpPolicy',env,n_steps=32,batch_size=16,n_epochs=2,seed=6,device='cpu')
    old={key:value.detach().clone() for key,value in model.policy.state_dict().items()}
    model.learn(64)
    assert any(not torch.equal(old[key],value) for key,value in model.policy.state_dict().items())
    path=tmp_path/'ppo.zip'
    model.save(path)
    loaded=MaskablePPO.load(path,device='cpu')
    obs,_=env.reset(seed=11)
    for _ in range(3):
        mask=env.action_masks()
        with torch.no_grad():
            probs=loaded.policy.get_distribution(torch.as_tensor(obs[None]),action_masks=mask).distribution.probs.numpy()[0]
        assert probs.sum()==pytest.approx(1.) and np.all(probs[~mask]==0)
        action=int(loaded.predict(obs,action_masks=mask,deterministic=True)[0])
        assert mask[action]
        obs,_,done,trunc,info=env.step(action)
        assert info['last_action']['valid']
        if done or trunc:break


def test_final_deployment_uses_recorded_probabilities_and_checks_model_files(tmp_path):
    from pathlib import Path
    import shutil
    from aegis.reinforcement.final_policy import FinalController, MODEL_ROOT

    with pytest.raises(FileNotFoundError,match='Final models unavailable'):
        FinalController('standard_v3',root=tmp_path)
    data=json.loads((MODEL_ROOT/'deployment.json').read_text())
    selected=data['predictive_v3']['checkpoint']
    shutil.copyfile(MODEL_ROOT/selected,tmp_path/selected)
    data['predictive_v3']['predictor_sha256']='changed'
    (tmp_path/'deployment.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='different predictor'):
        FinalController('predictive_v3',root=tmp_path)
    for mode in ('standard_v3','predictive_v3'):
        env=Environment(configure_preset(Config(mode=mode),'multiple'))
        for _ in range(5):env.step()
        ai=env.recorder.get(-1)['ai']
        scores,mask=np.array(ai['scores']),np.array(ai['mask'])
        assert ai['algorithm']=='ppo' and ai['decoded']['valid']
        assert scores[~mask].sum()==0 and scores.sum()==pytest.approx(1.)
        assert ai['action']==int(scores.argmax())
        assert (env.recorder.get(-1)['prediction'] is not None)==(mode=='predictive_v3')
