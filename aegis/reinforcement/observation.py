"""Fixed 143-dimensional [0,1] observation; standard risk channels are zero."""
import numpy as np
from aegis.simulation.state import Cell,Terrain
from aegis.agents.firefighter import Operational
from .strategic import sector_slices,sector_of

SECTOR_FEATURES=['burning_fraction','mean_intensity','healthy_fraction','burned_fraction','mean_fuel',
                 'mean_moisture','nearest_unit_distance','assigned_fraction','risk_mean','risk_max']
UNIT_FEATURES=['row','column','water','assignment_sector','destination_row','destination_column',
               'path_length','station_distance','accessible_neighbors']+[s.value for s in Operational]
OBS_SIZE=9*len(SECTOR_FEATURES)+8+3*len(UNIT_FEATURES)
OBS_SCHEMA=f'aegis-observation-v1-{OBS_SIZE}'


def observation(env,risk=None,max_ticks=300,current_tick=None):
    s=env.state;n=s.size
    channels=[]
    for i,sl in enumerate(sector_slices(n)):
        center=((sl[0].start+sl[0].stop-1)/2,(sl[1].start+sl[1].stop-1)/2)
        distance=min(abs(u.position[0]-center[0])+abs(u.position[1]-center[1]) for u in env.units)/(2*n)
        assigned=sum(u.assignment is not None and sector_of(u.assignment,n)==i for u in env.units)/3
        statuses=s.status[sl]
        prediction=np.zeros_like(s.fuel[sl]) if risk is None else risk[sl]
        channels.extend([np.mean(statuses==Cell.BURNING),np.mean(s.intensity[sl]),
            np.mean(statuses==Cell.HEALTHY),np.mean(statuses==Cell.BURNED),np.mean(s.fuel[sl]),
            np.mean(s.moisture[sl]),distance,assigned,np.mean(prediction),np.max(prediction)])
    angle=np.deg2rad(env.weather.direction)
    channels.extend([(np.cos(angle)+1)/2,(np.sin(angle)+1)/2,env.weather.speed/20,
                     np.mean(s.status==Cell.BURNING),np.mean(s.burn_history),np.mean(s.fuel),
                     max(0,1-(env.time if current_tick is None else current_tick)/max_ticks),np.mean(s.moisture)])
    accessible=s.traversable()
    for u in env.units:
        sector=sector_of(u.assignment,n) if u.assignment is not None else -1
        dest=u.destination or u.position
        neighbor=sum(0<=u.position[0]+dr<n and 0<=u.position[1]+dc<n and accessible[u.position[0]+dr,u.position[1]+dc]
                     for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)))/4
        station_distance=min(abs(u.position[0]-r)+abs(u.position[1]-c) for r,c in env.stations)/(2*n)
        channels.extend([u.position[0]/(n-1),u.position[1]/(n-1),u.water/u.capacity,
                         (sector+1)/9,dest[0]/(n-1),dest[1]/(n-1),len(u.path)/(n*n),station_distance,neighbor])
        channels.extend([float(u.status==status) for status in Operational])
    result=np.clip(np.asarray(channels,dtype=np.float32),0,1)
    if result.shape!=(OBS_SIZE,) or not np.isfinite(result).all():raise ValueError('Invalid RL observation')
    return result
