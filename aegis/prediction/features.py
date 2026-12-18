"""Schema v1: timestamp-only, vectorized spatial features shared by fit/inference."""
import hashlib
import numpy as np
from scipy.ndimage import uniform_filter, distance_transform_edt
from aegis.simulation.state import Cell, Terrain

NAMES = ['fuel','density','moisture','elevation','slope_x','slope_y','fire_distance',
         'wind_x','wind_y','wind_speed','fire_mean_3','fire_mean_7','fire_mean_11',
         'intensity_mean_3','intensity_mean_7','fuel_mean_7','water_mean_7','suppression_mean_7']
OFFSETS = [(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1) if dr or dc]
NAMES += [f'fire_{distance}_{dr}_{dc}' for distance in (1,3) for dr,dc in OFFSETS]
SCHEMA = 'aegis-features-v1-' + hashlib.sha256('|'.join(NAMES).encode()).hexdigest()[:12]


def eligible(state):
    return ((state.terrain == Terrain.FOREST) & (state.status == Cell.HEALTHY)
            & (state.fuel > 0) & (state.suppression <= 0))


def extract(state,weather):
    n=state.size
    fire=(state.status == Cell.BURNING).astype(np.float32)
    slope_y,slope_x=np.gradient(state.elevation)
    angle=np.deg2rad(weather.direction)
    constant=lambda value:np.full_like(state.fuel,value)
    avg=lambda a,k:uniform_filter(a.astype(np.float32),size=k,mode='constant')
    distance=distance_transform_edt(1-fire) if fire.any() else constant(n*2)
    features=[state.fuel,state.density,state.moisture,state.elevation/8,
              slope_x/4,slope_y/4,np.minimum(distance,20)/20,
              constant(np.cos(angle)),constant(np.sin(angle)),constant(weather.speed/20),
              avg(fire,3),avg(fire,7),avg(fire,11),avg(state.intensity,3),avg(state.intensity,7),
              avg(state.fuel,7),avg(state.terrain==Terrain.WATER,7),avg(state.suppression/12,7)]
    padded=np.pad(fire,3)
    for d in (1,3):
        for dr,dc in OFFSETS:
            features.append(padded[3+dr*d:3+dr*d+n,3+dc*d:3+dc*d+n])
    result=np.stack(features,axis=-1).astype(np.float32).reshape(-1,len(NAMES))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite prediction features')
    return result
