"""Trusted local prediction artifacts, full-state cache and strict feature checks."""
import hashlib
from pathlib import Path
import time
import joblib
import numpy as np
from .features import SCHEMA,NAMES,extract,eligible

DEFAULT=Path(__file__).resolve().parents[2]/'models/prediction/deployed.joblib'


class PredictionService:
    def __init__(self,path=DEFAULT):
        path=Path(path)
        if not path.exists():raise FileNotFoundError('Prediction model unavailable. Run: python lab.py prediction-train')
        artifact=joblib.load(path)  # trusted local generated files only
        if artifact.get('schema')!=SCHEMA or artifact.get('features')!=NAMES or artifact.get('horizon')!=5:
            raise ValueError('Prediction artifact schema/horizon incompatible')
        self.model=artifact['model'];self.name=artifact['name'];self.schema=SCHEMA
        self.artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        self.key=None;self.map=None;self.latency_ms=0.

    def predict(self,env):
        s=env.state
        digest=hashlib.blake2b(digest_size=16)
        for array in vars(s).values():digest.update(array.tobytes())
        digest.update(repr((env.weather.direction,env.weather.speed)).encode())
        key=digest.digest()
        if key==self.key:return self.map.copy()
        before=time.perf_counter()
        p=self.model.predict_proba(extract(s,env.weather))[:,1].reshape(s.status.shape)
        if not np.isfinite(p).all():raise ValueError('Model emitted nonfinite probability')
        self.map=np.where(eligible(s),np.clip(p,0,1),0).astype(np.float32)
        self.key=key;self.latency_ms=(time.perf_counter()-before)*1000
        return self.map.copy()
