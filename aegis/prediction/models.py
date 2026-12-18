"""Real supervised fit, separate-scenario calibration/selection and final evaluation."""
import json
from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV,calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_fscore_support,
                             confusion_matrix,brier_score_loss,precision_recall_curve)
from .features import SCHEMA,NAMES


def metrics(y,p,threshold):
    binary=p>=threshold
    precision,recall,f1,_=precision_recall_fscore_support(y,binary,average='binary',zero_division=0)
    observed,predicted=calibration_curve(y,p,n_bins=10,strategy='quantile')
    return {'precision':float(precision),'recall':float(recall),'f1':float(f1),
            'average_precision':float(average_precision_score(y,p)),
            'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            'brier':float(brier_score_loss(y,p)),'confusion_matrix':confusion_matrix(y,binary,labels=[0,1]).tolist(),
            'reliability':{'predicted':predicted.tolist(),'observed':observed.tolist()},'threshold':float(threshold)}


def train_models(dataset='data/wildfire.npz',directory='models/prediction'):
    started=time.perf_counter(); data=np.load(dataset)
    metadata=json.loads(Path(dataset).with_suffix('.json').read_text())
    if metadata['schema']!=SCHEMA:raise ValueError('Dataset feature schema mismatch')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    x,y=data['train_x'],data['train_y']
    # Natural prevalence fitting; balanced weighting is checked as a candidate, then calibrated.
    candidates={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=400,random_state=42)),
                'forest':RandomForestClassifier(n_estimators=64,max_depth=12,min_samples_leaf=12,
                            max_features=.7,n_jobs=2,random_state=42),
                'forest_balanced':RandomForestClassifier(n_estimators=64,max_depth=12,min_samples_leaf=12,
                            max_features=.7,class_weight='balanced_subsample',n_jobs=2,random_state=42)}
    report={};artifacts={}
    for name,estimator in candidates.items():
        before=time.perf_counter();estimator.fit(x,y)
        uncal=estimator.predict_proba(data['validation_x'])[:,1]
        calibrated=CalibratedClassifierCV(FrozenEstimator(estimator),method='sigmoid')
        calibrated.fit(data['calibration_x'],data['calibration_y'])
        val=calibrated.predict_proba(data['validation_x'])[:,1]
        # Calibration variant selected only by validation Brier score.
        use_cal=brier_score_loss(data['validation_y'],val)<brier_score_loss(data['validation_y'],uncal)
        model=calibrated if use_cal else estimator
        val=val if use_cal else uncal
        precision,recall,thresholds=precision_recall_curve(data['validation_y'],val)
        f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        threshold=float(thresholds[int(np.argmax(f))])
        artifact={'schema':SCHEMA,'features':NAMES,'horizon':5,'model':model,'name':name,'threshold':threshold,
                  'training_seeds':metadata['partitions']['train']['seeds'],'calibrated':bool(use_cal)}
        path=directory/f'{name}.joblib';joblib.dump(artifact,path,compress=3)
        report[name]={'fit_calibrate_seconds':time.perf_counter()-before,'calibrated':bool(use_cal),
                      'uncalibrated_validation_brier':float(brier_score_loss(data['validation_y'],uncal)),
                      'calibrated_validation_brier':float(brier_score_loss(data['validation_y'],calibrated.predict_proba(data['validation_x'])[:,1])),
                      'validation':metrics(data['validation_y'],val,threshold),'bytes':path.stat().st_size}
        artifacts[name]=artifact
        print(name,'validation AP',report[name]['validation']['average_precision'],flush=True)
    # AP primary; report calibration and latency tradeoffs rather than using model names.
    selected=max(report,key=lambda k:report[k]['validation']['average_precision'])
    joblib.dump(artifacts[selected],directory/'deployed.joblib',compress=3)
    # Test is evaluated after all choices are frozen.
    for name,artifact in artifacts.items():
        p=artifact['model'].predict_proba(data['test_x'])[:,1]
        report[name]['test']=metrics(data['test_y'],p,artifact['threshold'])
        batch=data['test_x'][:1600]
        samples=[]
        for _ in range(20):
            before=time.perf_counter();artifact['model'].predict_proba(batch);samples.append(time.perf_counter()-before)
        report[name]['batch_1600_ms']=1000*float(np.median(samples))
    prevalence=float(data['train_y'].mean())
    report['climatology']={'probability':prevalence,'test':metrics(data['test_y'],np.full(len(data['test_y']),prevalence),.5)}
    result={'selected':selected,'schema':SCHEMA,'models':report,'seconds':time.perf_counter()-started,
            'dataset':str(dataset),'selection':'Maximum validation average precision; calibration chosen by validation Brier; threshold by validation F1; test untouched until choices frozen.'}
    (directory/'evaluation.json').write_text(json.dumps(result,indent=2))
    return result
