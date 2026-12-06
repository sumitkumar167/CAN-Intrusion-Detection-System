"""Time-ordered validation, final evaluation, and held-out-recording experiments."""
import argparse
import io
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from data import FILES, FEATURES, sampled_recording

# Ablation experiment: exclude time since the same CAN ID.
FEATURES = [feature for feature in FEATURES if feature != "dt_same_id"]

SEED = 42
class UnseenID(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.ids_ = set(X.loc[np.asarray(y) == 0, 'can_id']); self.classes_ = np.array([0, 1]); return self
    def predict(self, X):
        return (~X.can_id.isin(self.ids_)).astype(int).to_numpy()

def scaled(model): return Pipeline([('scale', StandardScaler()), ('model', model)])
def catalog():
    return {
      'majority': (DummyClassifier(strategy='most_frequent'), {}),
      'unseen_id': (UnseenID(), {}),
      'logistic': (scaled(LogisticRegression(max_iter=500, random_state=SEED)), {'model__C':[.01,.1,1,10]}),
      'tree': (DecisionTreeClassifier(random_state=SEED), {'max_depth':[3,8,12,None], 'min_samples_leaf':[1,5,20]}),
      'forest': (RandomForestClassifier(n_jobs=-1, random_state=SEED), {'n_estimators':[50,100], 'max_depth':[8,12,None], 'min_samples_leaf':[1,5]}),
      'boosting': (HistGradientBoostingClassifier(random_state=SEED), {'max_iter':[100,200], 'max_depth':[3,6,None], 'learning_rate':[.05,.1,.2]}),
      'svm': (scaled(LinearSVC(random_state=SEED, max_iter=5000)), {'model__C':[.01,.1,1]}),
      'mlp': (scaled(MLPClassifier(max_iter=200, random_state=SEED)), {'model__hidden_layer_sizes':[(16,),(32,),(32,16)], 'model__alpha':[.0001,.001]})}

def scores(model, X):
    if hasattr(model, 'predict_proba'): return model.predict_proba(X)[:,1]
    if hasattr(model, 'decision_function'): return model.decision_function(X)
    return model.predict(X)

def metrics(model, frame):
    X, y = frame[FEATURES], frame.label
    pred = model.predict(X); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {'precision': precision_score(y,pred,zero_division=0), 'recall': recall_score(y,pred,zero_division=0),
      'f1': f1_score(y,pred,zero_division=0), 'average_precision': average_precision_score(y,scores(model,X)),
      'tn':tn, 'fp':fp, 'fn':fn, 'tp':tp, 'false_positive_rate': fp/(fp+tn) if fp+tn else np.nan}

def measure(model, frame):
    X = frame[FEATURES].iloc[:1000]; model.predict(X); samples=[]
    for _ in range(5):
        start=time.perf_counter(); model.predict(X); samples.append((time.perf_counter()-start)*1e6/len(X))
    buf=io.BytesIO(); joblib.dump(model,buf)
    return {'serialized_kb':len(buf.getvalue())/1024, 'median_ms_per_1000':float(np.median(samples)), 'timing_batch':len(X)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--output-dir',type=Path,default=Path('results'))
    p.add_argument('--cap',type=int,default=30000,help='maximum rows sampled per recording per split')
    p.add_argument('--trials',type=int,default=3); p.add_argument('--models',nargs='+',choices=list(catalog()),default=list(catalog()))
    args=p.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.trials < 1: p.error('--trials must be positive')
    recordings={}; manifest=[]
    for i,(name,file) in enumerate(FILES.items()):
        print('Loading',name,flush=True); frames, rows=sampled_recording(args.data_dir/file,name,args.cap,SEED+i)
        recordings[name]=frames; manifest.extend(rows)
    pd.DataFrame(manifest).to_csv(args.output_dir/'split_manifest.csv',index=False)
    train=pd.concat([x[0] for x in recordings.values()],ignore_index=True)
    valid=pd.concat([x[1] for x in recordings.values()],ignore_index=True)
    test=pd.concat([x[2] for x in recordings.values()],ignore_index=True)
    # One chronological validation interval per recording; no test data used for selection.
    comparison=[]; breakdown=[]; choices={}; fitted={}
    for name in args.models:
        print('Tuning',name,flush=True); base,space=catalog()[name]
        candidates=list(ParameterSampler(space,n_iter=min(args.trials, int(np.prod([len(x) for x in space.values()]))),random_state=SEED)) if space else [{}]
        best=None
        for params in candidates:
            model=clone(base).set_params(**params); model.fit(train[FEATURES],train.label)
            score=f1_score(valid.label,model.predict(valid[FEATURES]),zero_division=0)
            if best is None or score>best[0]: best=(score,params)
        choices[name]={'candidates':candidates,'selected':best[1],'validation_f1':best[0]}
    (args.output_dir/'tuning.json').write_text(json.dumps(choices,indent=2,default=str))
    development=pd.concat([train,valid],ignore_index=True)
    for name in args.models:
        print('Testing',name,flush=True); model=clone(catalog()[name][0]).set_params(**choices[name]['selected'])
        model.fit(development[FEATURES],development.label); fitted[name]=model
        comparison.append({'model':name,**metrics(model,test),**measure(model,test)})
        for rec,frame in test.groupby('recording'):
            breakdown.append({'model':name,'recording':rec,'n':len(frame),**metrics(model,frame)})
        joblib.dump(model,args.output_dir/f'{name}.joblib')
    pd.DataFrame(comparison).to_csv(args.output_dir/'model_comparison.csv',index=False)
    pd.DataFrame(breakdown).to_csv(args.output_dir/'per_recording.csv',index=False)
    # Fixed settings selected above are not reused: each held-out recording remains unseen
    # in training and model selection. Defaults make this a separate, untuned experiment.
    robustness=[]
    for held in recordings:
        fit=pd.concat([frames[0] for name,frames in recordings.items() if name != held],ignore_index=True)
        target=recordings[held][2]
        for name in args.models:
            model=clone(catalog()[name][0]); model.fit(fit[FEATURES],fit.label)
            robustness.append({'held_out':held,'model':name,'n':len(target),**metrics(model,target)})
    pd.DataFrame(robustness).to_csv(args.output_dir/'unseen_recording.csv',index=False)
    # Per-feature importance for tree and forest (impurity based, potentially biased).
    importance=[]
    for name in ('tree','forest'):
        if name in fitted:
            importance.extend({'model':name,'feature':f,'importance':float(v)} for f,v in zip(FEATURES,fitted[name].feature_importances_))
    pd.DataFrame(importance,columns=['model','feature','importance']).to_csv(args.output_dir/'feature_importance.csv',index=False)
    metadata={'seed':SEED,'cap_per_recording_per_split':args.cap,'trials':args.trials,'models':args.models,
              'python':platform.python_version(),'platform':platform.platform(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (args.output_dir/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Saved results to',args.output_dir,flush=True)
if __name__=='__main__': main()
