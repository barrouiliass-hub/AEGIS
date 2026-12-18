import copy
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from aegis.prediction.dataset import scenario,future_labels,generate
from aegis.prediction.features import extract,eligible,SCHEMA,NAMES
from aegis.prediction.service import PredictionService
from aegis.simulation.state import Cell,Terrain
from aegis.reinforcement.gym_env import WildfireEnv
from aegis.reinforcement.observation import observation,OBS_SIZE
from aegis.reinforcement.strategic import execute,sector_of
from aegis.reinforcement.reward import ledger,reward_components


@pytest.fixture(scope='module')
def predictor(tmp_path_factory):
    env=scenario(1000);x=extract(env.state,env.weather)
    y,_=future_labels(env,seed=2)
    assert y.any()
    model=RandomForestClassifier(n_estimators=8,max_depth=4,random_state=4).fit(x,y.ravel())
    path=tmp_path_factory.mktemp('model')/'model.joblib'
    joblib.dump({'model':model,'schema':SCHEMA,'features':NAMES,'horizon':5,'name':'test_fitted'},path)
    return PredictionService(path)


def test_counterfactual_labels_isolated_deterministic_and_eligible():
    env=scenario(1001,'traditional');before=env.snapshot();rng=copy.deepcopy(env.rng.bit_generator.state)
    y,mask=future_labels(env,seed=99)
    other,_=future_labels(env,seed=99)
    assert np.array_equal(y,other) and not y[~mask].any()
    assert env.snapshot()==before and env.rng.bit_generator.state==rng
    assert y.dtype==np.uint8 and y.shape==(40,40)
    assert not mask[env.state.status==Cell.BURNING].any()
    with pytest.raises(ValueError):future_labels(env,remaining=4)


def test_labels_include_reignition_not_only_new_history():
    env=scenario(1000);env.state.burn_history[:]=True
    labels,mask=future_labels(env,seed=2)
    assert labels.sum()>0  # all cells already have history, but healthy cells may ignite again


def test_features_no_future_or_rng_leakage():
    env=scenario(1000);first=extract(env.state,env.weather)
    rng=copy.deepcopy(env.rng.bit_generator.state)
    future_labels(env,seed=999)
    env.rng.random(100)
    assert np.array_equal(first,extract(env.state,env.weather))
    env.rng.bit_generator.state=rng
    assert first.shape==(1600,len(NAMES)) and np.isfinite(first).all()


def test_seed_partitions_and_dataset_determinism(tmp_path):
    first=tmp_path/'first.npz';second=tmp_path/'second.npz'
    manifest=generate(first,2,1,1,1);generate(second,2,1,1,1)
    a,b=np.load(first),np.load(second)
    for key in a.files:assert np.array_equal(a[key],b[key])
    sets=[set(v['seeds']) for v in manifest['partitions'].values()]
    assert len(set.union(*sets))==sum(map(len,sets))
    assert all(v['invalid']==0 and v['missing']==0 for v in manifest['partitions'].values())


def test_prediction_serialization_mask_cache_and_no_mutation(predictor):
    env=scenario(1000);before=env.snapshot();rng=copy.deepcopy(env.rng.bit_generator.state)
    p=predictor.predict(env)
    assert p.shape==(40,40) and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    assert not p[~eligible(env.state)].any()
    q=predictor.predict(env);p[:]=100
    assert q.max()<=1 and predictor.predict(env).max()<=1
    assert env.snapshot()==before and env.rng.bit_generator.state==rng
    env.set_weather(200,9)
    assert predictor.predict(env).shape==(40,40)


def test_invalid_schema_and_missing_model(tmp_path):
    path=tmp_path/'bad.joblib';joblib.dump({'schema':'invalid'},path)
    with pytest.raises(ValueError):PredictionService(path)
    with pytest.raises(FileNotFoundError):PredictionService(tmp_path/'missing.joblib')


def test_policy_missing_and_incompatible_metadata_fail_explicitly(tmp_path):
    from aegis.reinforcement.deployment import LearnedController
    with pytest.raises(FileNotFoundError,match='trained policy missing'):
        LearnedController('dqn',model_root=tmp_path)
    directory=tmp_path/'dqn';directory.mkdir()
    (directory/'best.zip').write_bytes(b'not a policy')
    (directory/'metadata.json').write_text(json.dumps({'mode':'dqn','observation_schema':'wrong-schema'}))
    with pytest.raises(ValueError,match='metadata incompatible'):
        LearnedController('dqn',model_root=tmp_path)


@pytest.mark.parametrize('predictive',[False,True])
def test_gym_and_sb3_checkers(predictive,predictor):
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.env_checker import check_env as sb_check
    env=WildfireEnv(predictive,predictor=predictor,seeds=[1000],max_ticks=12,scheduled=False)
    check_env(env,skip_render_check=True);sb_check(env)
    a,_=env.reset(seed=12);b,_=env.reset(seed=12)
    assert np.array_equal(a,b) and env.observation_space.contains(a)
    assert a.shape==(OBS_SIZE,)
    if not predictive:assert np.all(a[:90].reshape(9,10)[:,8:]==0)


def test_valid_policy_assignment_influences_units():
    env=scenario(1000);target=tuple(np.argwhere(env.state.status==Cell.BURNING)[0])
    action=sector_of(target,40)
    result=execute(env,action)
    assert result['valid'] and env.units[0].assignment is not None
    assert sector_of(env.units[0].assignment,40)==action
    execute(env,30)
    assert env.units[0].assignment is None and env.units[0].path==[]


def test_invalid_actions_are_safe_and_water_rules_win():
    env=scenario(1000);before=env.units[0].snapshot()
    empty=next(i for i in range(9) if not np.any(env.state.status[__import__('aegis.reinforcement.strategic',fromlist=['sector_slices']).sector_slices(40)[i]]==Cell.BURNING))
    assert not execute(env,empty)['valid']
    assert env.units[0].snapshot()==before
    env.units[0].water=0
    assert not execute(env,0)['valid']
    wrapper=WildfireEnv();wrapper.reset(seed=4)
    with pytest.raises(ValueError):wrapper.step(34)


def test_reward_damage_and_burnout_not_extinguish_farming():
    env=scenario(1000);before=ledger(env)
    base=reward_components(env,before,{'valid':True})
    assert sum(base.values())==0
    env.units[0].extinguished+=1000
    assert sum(reward_components(env,before,{'valid':True}).values())==0
    env.state.burn_history[env.state.terrain==Terrain.FOREST]=True
    parts=reward_components(env,before,{'valid':False},terminal=True)
    assert parts['damage']<0 and parts['terminal']==0 and parts['invalid']<0


def test_termination_truncation_and_finite_rewards():
    env=WildfireEnv(max_ticks=1,scheduled=False);obs,_=env.reset(seed=1)
    _,reward,term,trunc,info=env.step(33)
    assert np.isfinite(reward) and (term or trunc) and info['time']==1
    env=WildfireEnv(scheduled=False);env.reset(seed=1)
    env.env.state.status[env.env.state.status==Cell.BURNING]=Cell.SUPPRESSED
    _,_,term,trunc,_=env.step(33)
    assert term and not trunc


def test_genuine_short_training_updates_and_checkpoint(tmp_path):
    import torch
    from stable_baselines3 import DQN
    from aegis.reinforcement.training import train_policy
    result=train_policy(False,steps=320,seed=6,directory=tmp_path)
    assert result['parameters_changed'] and (tmp_path/'best.zip').exists() and (tmp_path/'replay.pkl').exists()
    model=DQN.load(tmp_path/'best.zip',device='cpu')
    env=WildfireEnv();obs,_=env.reset(seed=4)
    with torch.no_grad():q=model.q_net(torch.as_tensor(obs[None])).numpy()
    assert q.shape==(1,34) and np.isfinite(q).all()
    action=int(model.predict(obs,deterministic=True)[0]);env.step(action)
    assert env.env.time>0
    continued=train_policy(False,steps=40,seed=6,directory=tmp_path,resume=True)
    assert continued['parameters_changed'] and continued['decisions_total']>=360 and continued['resumed']


@pytest.mark.parametrize('mode',['dqn','predictive'])
def test_deployed_models_real_actions_and_replay(mode):
    from aegis.config import Config
    from aegis.simulation.environment import Environment
    env=Environment(Config(mode=mode))
    for _ in range(8):env.step()
    assert env.ai['controller']==mode and len(env.ai['top_q'])==5
    assert env.ai['training_decisions']>256
    frame=env.recorder.get(-1);frame['ai']['top_q'][0]['q']=999999
    assert env.ai['top_q'][0]['q']!=999999
    snapshot=env.snapshot();snapshot['ai']['top_q'][0]['q']=999999
    assert env.ai['top_q'][0]['q']!=999999
    if mode=='predictive':
        assert env.recorder.get(-1)['prediction'] is not None
    env.reset();assert env.time==0 and not env.ai
