"""Shared feature extraction and versioned no-further-suppression forecasts."""
from functools import lru_cache
import hashlib
from pathlib import Path
import time

import joblib
import numpy as np

from .features import SCHEMA, NAMES, eligible, extract
from .service import DEFAULT

HORIZONS = (5, 15, 30)
MODEL_DIR = DEFAULT.parents[1] / 'm04a'


def load_forecast(path, horizon):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return _load_version(path,horizon,digest)


@lru_cache(maxsize=8)
def _load_version(path, horizon, digest):
    artifact = joblib.load(path)
    if (artifact.get('schema') != SCHEMA or artifact.get('features') != NAMES
            or artifact.get('horizon') != horizon):
        raise ValueError(f'Forecast artifact {path.name} is incompatible with {horizon}-tick inference')
    return artifact['model'], artifact['name'], digest


class ForecastFamily:
    def __init__(self, directory=MODEL_DIR):
        directory = Path(directory)
        self.artifacts = {h: load_forecast(DEFAULT if h == 5 else directory / f'horizon-{h}.joblib', h)
                          for h in HORIZONS}
        self.key = None
        self.features = None
        self.maps = {}
        self.latency_ms = 0.

    @property
    def digests(self):
        return {str(h): artifact[2] for h, artifact in self.artifacts.items()}

    def identity(self, horizon):
        return self.artifacts[horizon][1]

    def predict(self, env, horizon=5):
        started = time.perf_counter()
        state = env.state
        digest = hashlib.blake2b(digest_size=16)
        for array in vars(state).values():
            digest.update(array.tobytes())
        digest.update(repr((env.weather.direction, env.weather.speed)).encode())
        key = digest.digest()
        if key != self.key:
            self.key = key
            self.features = extract(state, env.weather)
            self.maps.clear()
        if horizon not in self.maps:
            model = self.artifacts[horizon][0]
            probability = model.predict_proba(self.features)[:, 1].reshape(state.status.shape)
            if not np.isfinite(probability).all():
                raise ValueError('Forecast returned nonfinite probability')
            self.maps[horizon] = np.where(eligible(state), np.clip(probability,0,1),0).astype(np.float32)
        self.latency_ms = (time.perf_counter()-started)*1000
        return self.maps[horizon].copy()

    def all(self, env):
        return {h:self.predict(env,h) for h in HORIZONS}
