"""Re-evaluate saved trusted predictors without fitting or changing thresholds."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from aegis.prediction.features import SCHEMA
from aegis.prediction.models import metrics

data=np.load('data/wildfire.npz');result={}
for name in ('logistic','forest','forest_balanced'):
    artifact=joblib.load(f'models/prediction/{name}.joblib')
    if artifact['schema']!=SCHEMA:raise ValueError('Schema mismatch')
    p=artifact['model'].predict_proba(data['test_x'])[:,1]
    result[name]=metrics(data['test_y'],p,artifact['threshold'])
Path('experiments').mkdir(exist_ok=True)
Path('experiments/prediction_recheck.json').write_text(json.dumps(result,indent=2))
print(json.dumps({name:row['average_precision'] for name,row in result.items()},indent=2))
