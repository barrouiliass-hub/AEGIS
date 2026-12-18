import json
import subprocess
import sys
from dataclasses import replace
import numpy as np
import pytest
from aegis.config import Config
from aegis.simulation.environment import Environment
from aegis.simulation.state import Cell, Terrain
from aegis.simulation import fire_model
from aegis.agents.pathfinding import astar
from aegis.agents.firefighter import Operational
from aegis.timeline.recorder import Recorder
from aegis.timeline.replay import load
from aegis.reinforcement.interfaces import decode_action


def quiet(mode='traditional', **kwargs):
    env=Environment(Config(mode=mode,**kwargs))
    env.state.status[env.state.status==Cell.BURNING]=Cell.HEALTHY
    env.state.intensity[:]=0
    env.state.burn_history[:]=False
    return env


def test_reproducible_initialization_and_terrain():
    a,b=Environment(),Environment()
    assert a.snapshot()==b.snapshot()
    assert not np.array_equal(a.state.elevation,Environment(Config(seed=43)).state.elevation)


@pytest.mark.parametrize('size',[12,40,64])
def test_terrain_dimensions_and_connected_stations(size):
    env=Environment(Config(size=size))
    for array in vars(env.state).values():
        assert array.shape==(size,size)
    for u in env.units:
        assert env.state.traversable()[u.position]
        for station in env.stations:
            assert astar(env.state.traversable(),u.position,station) is not None


def test_bounds_and_noncombustible():
    env=Environment(Config(mode='none',wind_speed=20,moisture=0,spread_rate=1))
    p=fire_model.ignition_probabilities(env.state,env.weather,1)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    for r,c in np.argwhere(env.state.terrain!=Terrain.FOREST):
        assert not env.ignite((int(r),int(c)))
    for _ in range(40):
        env.step()
    blocked=env.state.terrain!=Terrain.FOREST
    assert np.all(env.state.status[blocked]==Cell.NONCOMBUSTIBLE)
    assert not env.state.burn_history[blocked].any()
    assert not env.ignite((-1,4)) and not env.ignite((400,4))


def test_fuel_and_burned_transition():
    env=quiet('none',fuel_consumption=.5)
    pos=(15,12)
    assert env.ignite(pos)
    before=env.state.fuel[pos]
    env.step()
    assert 0<=env.state.fuel[pos]<before
    for _ in range(6):
        env.step()
    assert env.state.fuel[pos]==0
    assert env.state.status[pos]==Cell.BURNED
    assert env.state.burn_history[pos]
    assert env.state.intensity[pos]==0


def test_suppression_preserves_fuel_and_history_then_expires():
    env=quiet('none')
    pos=(15,12);env.ignite(pos)
    fuel=env.state.fuel[pos]
    assert fire_model.suppress(env.state,pos,1)
    assert env.state.status[pos]==Cell.SUPPRESSED
    assert env.state.fuel[pos]==fuel and env.state.burn_history[pos]
    assert not env.ignite(pos)
    for _ in range(12):
        env.step()
    assert env.state.status[pos]==Cell.HEALTHY
    assert env.state.burn_history[pos]


def test_spread_is_synchronous():
    env=quiet('none',spread_rate=1,moisture=0)
    pos=(18,14)
    env.ignite(pos)
    env.step()
    for r,c in np.argwhere(env.state.status==Cell.BURNING):
        assert max(abs(int(r)-pos[0]),abs(int(c)-pos[1]))<=1


def test_moisture_and_wind_affect_probability():
    env=quiet('none')
    env.ignite((18,14))
    env.state.moisture[:]=0
    dry=fire_model.ignition_probabilities(env.state,env.weather,.3)
    env.state.moisture[:]=1
    assert fire_model.ignition_probabilities(env.state,env.weather,.3).sum()==0
    env.state.moisture[:]=0
    env.weather.set(180,12)
    windy=fire_model.ignition_probabilities(env.state,env.weather,.3)
    assert dry.sum()>0 and not np.allclose(windy,dry)


def test_no_boundary_wrap():
    env=quiet('none');env.ignite((0,0))
    p=fire_model.ignition_probabilities(env.state,env.weather,.4)
    assert np.all(p[-1,:]==0) and np.all(p[:,-1]==0)


def test_astar_obstacles_and_shortest_path():
    grid=np.ones((7,7),bool);grid[1:6,3]=False
    path=astar(grid,(3,1),(3,5))
    assert len(path)==10
    previous=(3,1)
    for pos in path:
        assert grid[pos] and sum(abs(a-b) for a,b in zip(previous,pos))==1
        previous=pos
    assert path[-1]==(3,5)


def test_astar_unreachable_and_same_location():
    grid=np.ones((5,5),bool);grid[:,2]=False
    assert astar(grid,(0,0),(4,4)) is None
    assert astar(grid,(0,0),(0,0))==[]
    assert astar(grid,(0,0),(0,2)) is None
    assert astar(grid,(0,0),(8,8)) is None


def test_valid_assignments_and_no_duplicates():
    env=quiet()
    for pos in ((14,12),(16,13),(18,14)):
        env.ignite(pos)
    env.controller.assign(env)
    targets=[u.assignment for u in env.units if u.assignment is not None]
    assert len(targets)==3 and len(set(targets))==3
    for u in env.units:
        assert env.state.status[u.assignment]==Cell.BURNING
        assert all(env.state.traversable()[p] for p in u.path)


def test_suppression_water_and_autonomous_refill():
    env=quiet();u=env.units[0]
    target=(u.position[0]+1,u.position[1]);env.ignite(target)
    u.assignment=target
    u.tick(env)
    assert u.water<100 and u.water_used>0
    assert u.status==Operational.SUPPRESSING
    u.water=0
    for _ in range(30):
        u.tick(env)
        if u.status==Operational.IDLE:
            break
    assert u.water==u.capacity and u.status==Operational.IDLE
    assert u.position in env.stations
    assert any('refilled' in e for e in env.events)


def test_path_replan_avoids_new_fire():
    env=quiet();u=env.units[0]
    # Navigate on forest to expose a newly blocked next waypoint.
    u.position=(15,12);u.destination=(15,16)
    assert u.plan(env,u.destination)
    hazard=u.path[0];env.ignite(hazard)
    u.status=Operational.NAVIGATING
    u.tick(env)
    assert u.position!=hazard and env.state.status[u.position]!=Cell.BURNING
    assert any('replanning' in e for e in env.events)


def test_unreachable_assignment_safe():
    env=quiet();u=env.units[0]
    env.state.terrain[:]=Terrain.WATER
    env.state.terrain[u.position]=Terrain.ROAD
    u.water=0
    u.tick(env)
    assert u.status==Operational.REPLANNING and u.path==[]


def test_evacuates_cell_ignited_under_unit():
    env=quiet();u=env.units[0]
    u.position=(15,12);env.ignite(u.position)
    u.refill_route(env)
    u.tick(env)
    assert env.state.status[u.position]!=Cell.BURNING


def test_no_intervention_does_not_move_or_consume():
    env=Environment(Config(mode='none'))
    positions=[u.position for u in env.units]
    for _ in range(40):
        env.step()
    assert [u.position for u in env.units]==positions
    assert all(u.water==100 for u in env.units)


@pytest.mark.parametrize('seed',[0,7,42,144])
@pytest.mark.parametrize('mode',['none','traditional'])
def test_complete_episodes_deterministic(seed,mode):
    a,b=Environment(Config(seed=seed,mode=mode)),Environment(Config(seed=seed,mode=mode))
    for env in (a,b):
        for tick in range(100):
            if tick==10:
                env.set_weather(250,7,.3)
                env.ignite((20,18))
            env.step()
        assert env.time==100
        assert np.all(env.state.fuel>=0)
        assert set(np.unique(env.state.status)).issubset(set(Cell))
        assert all(0<=u.water<=u.capacity for u in env.units)
        assert np.array_equal(env.state.burn_history,env.state.burn_history.astype(bool))
    assert a.snapshot()==b.snapshot()


def test_reset_restarts_same_scenario():
    env=Environment();initial=env.snapshot()
    for _ in range(25):env.step()
    env.reset()
    assert env.snapshot()==initial and len(env.recorder)==1


def test_snapshot_isolation_bounded_recording_and_round_trip(tmp_path):
    env=Environment(Config(record_limit=4))
    for _ in range(8):env.step()
    assert len(env.recorder)==4
    assert env.recorder.get(0)['time']==5
    frame=env.recorder.get(-1);frame['arrays']['fuel'][0][0]=-999
    assert env.state.fuel[0,0]>=0 and env.recorder.get(-1)['arrays']['fuel'][0][0]>=0
    path=tmp_path/'test.aegis'
    env.recorder.save(path,env.config.as_dict())
    metadata,replay=load(path)
    assert metadata==env.config.as_dict()
    assert replay.get(-1)==env.snapshot()


def test_headless_cli_no_graphics(tmp_path):
    output=tmp_path/'run.json'
    subprocess.run([sys.executable,'main.py','--headless','--steps','12','--output',str(output)],check=True,capture_output=True)
    data=json.loads(output.read_text())
    assert data['metrics']['step']==12 and data['graphics_imported'] is False


@pytest.mark.parametrize('action',[0,8,9,26,27,29,30,32,33])
def test_future_action_contract(action):
    result=decode_action(action)
    assert result[0] in ('assign','refill','hold','maintain')


@pytest.mark.parametrize('kwargs',[{'size':5},{'mode':'DQN'},{'moisture':2},{'wind_speed':float('nan')},{'record_limit':0},{'seed':-1}])
def test_configuration_errors(kwargs):
    with pytest.raises(ValueError):Config(**kwargs)


def test_weather_rejects_invalid_without_mutation():
    env=Environment();before=env.snapshot()
    with pytest.raises(ValueError):env.set_weather(0,99,.5)
    assert env.snapshot()==before
    with pytest.raises(ValueError):env.set_weather(0,3,float('nan'))
    assert env.snapshot()==before
