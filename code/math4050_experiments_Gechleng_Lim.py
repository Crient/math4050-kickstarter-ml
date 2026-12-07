"""Gechleng Lim: bounded 2024/2025 experiments. Never scores 2026.

Run: .venv/bin/python code/math4050_experiments_Gechleng_Lim.py --run
Each candidate runs in an isolated process with a 300-second wall-time budget.
Results resume only when the spec, source hash and package versions match.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import argparse,hashlib,json,time,warnings,subprocess,sys,importlib.metadata,traceback
import numpy as np
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC,LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn import config_context
from math4050_data_Gechleng_Lim import ROOT,load_math_campaigns,MATH_FEATURES
from kickstarter import evaluate

RESULTS=ROOT/'data/math4050/validation_Gechleng_Lim'
NUM=['funding_goal_usd','duration_days','title_word_count','blurb_word_count','project_age_at_launch_days']
CAT=['launch_month','main_category','country','subcategory','launch_weekday']
SEED=42
BUDGET=300

def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)

def log_numeric(x):
    x=np.array(x,dtype=float,copy=True)
    x[:,[0,4]]=np.log1p(x[:,[0,4]])
    return x

def preprocessing(log=False):
    numeric=[('impute',SimpleImputer(strategy='median'))]
    if log:numeric.append(('log1p_goal_age',FunctionTransformer(log_numeric, feature_names_out='one-to-one')))
    numeric.append(('scale',StandardScaler()))
    return ColumnTransformer([('numeric',Pipeline(numeric),NUM),('categorical',OneHotEncoder(handle_unknown='ignore'),CAT)])

def plan():
    specs=[]
    def add(family,params,label=None,representation='primary',**extra):
        specs.append(dict(id=label or f'{family}_{len(specs):02d}',family=family,params=params,representation=representation,**extra))
    for c in [.01,.1,1,10]:add('LinearSVC',{'C':c,'dual':False,'max_iter':10000,'random_state':SEED})
    # Runtime pilot is first RBF configuration. A timeout stops this kernel grid.
    for c in [.1,1,10]:add('RBF_SVC',{'C':c,'gamma':'scale','probability':False,'cache_size':512})
    for gamma in [.001,.1]:add('RBF_SVC',{'C':1,'gamma':gamma,'probability':False,'cache_size':512})
    for arch in [(32,),(64,),(64,32)]:
        for alpha in [.0001,.01]:
            add('MLP',{'hidden_layer_sizes':arch,'alpha':alpha,'solver':'adam','learning_rate_init':.001,'batch_size':256,'max_iter':200,'early_stopping':False,'random_state':SEED,'tol':1e-4,'n_iter_no_change':20})
    add('PCA_Logistic',{'C':1.,'max_iter':1000},label='PCA_matched_no_reduction',components=None)
    for k in [5,20,50,100]:add('PCA_Logistic',{'C':1.,'max_iter':1000},components=k)
    # Complete bounded reproduction of the historical sweeps: newly measured, separate evidence.
    add('Null',{'strategy':'most_frequent'})
    for c in [.01,.1,1,10,100]:add('LogisticRegression',{'C':c,'max_iter':1000})
    for depth in [1,2,3,5,8,12,20,None]:add('DecisionTree',{'max_depth':depth,'random_state':SEED})
    for depth in [5,8,12,20,None]:add('RandomForest',{'n_estimators':100,'max_depth':depth,'max_features':'sqrt','bootstrap':True,'random_state':SEED,'n_jobs':2})
    for k in [1,5,15,31,51]:add('KNN',{'n_neighbors':k,'weights':'uniform','metric':'euclidean','algorithm':'brute','n_jobs':2})
    # Matched representation sensitivity; configurations fixed before seeing new results.
    add('LinearSVC',{'C':1,'dual':False,'max_iter':10000,'random_state':SEED},representation='log1p_goal_age')
    add('RBF_SVC',{'C':1,'gamma':'scale','probability':False,'cache_size':512},representation='log1p_goal_age')
    for k in [5,15]:add('KNN',{'n_neighbors':k,'weights':'uniform','metric':'euclidean','algorithm':'brute','n_jobs':2},representation='log1p_goal_age')
    # Six paired/one-factor contrasts, not a Cartesian grid.
    for depth,n,rate in [(1,100,.1),(2,100,.1),(3,100,.1),(2,50,.1),(2,200,.1),(2,200,.05)]:
        add('GradientBoosting',{'max_depth':depth,'n_estimators':n,'learning_rate':rate,'random_state':SEED})
    for depth,n,rate,reg in [(2,100,.1,1),(3,100,.1,1),(4,100,.1,1),(3,50,.1,1),(3,200,.05,1),(3,100,.1,10)]:
        add('XGBoost',{'max_depth':depth,'n_estimators':n,'learning_rate':rate,'reg_lambda':reg,'reg_alpha':0.,'tree_method':'hist','objective':'binary:logistic','eval_metric':'logloss','n_jobs':2,'random_state':SEED})
    return specs

def clean_json(value):
    if isinstance(value,dict): return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean_json(v) for v in value]
    if isinstance(value,np.ndarray): return clean_json(value.tolist())
    if isinstance(value,np.generic): return clean_json(value.item())
    if isinstance(value,float) and not np.isfinite(value): return str(value)
    return value

def context():
    return {'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','xgboost','matplotlib']},'python':sys.version.split()[0]}

def metrics(y,pred):
    r=evaluate(y,pred)
    r.update(classification_error_rate=1-r['accuracy'],missed_failures=r['confusion_matrix'][0][1],n=len(y))
    return r

def worker(spec):
    original,frame=load_math_campaigns(ROOT)
    # Explicitly discard every other launch year before constructing any model inputs.
    frame=frame.loc[frame.launch_year.isin([2024,2025])].copy()
    tr=frame.loc[frame.launch_year==2024];va=frame.loc[frame.launch_year==2025]
    X=tr[MATH_FEATURES].copy();V=va[MATH_FEATURES].copy();y=tr.success;v=va.success
    X[NUM]=X[NUM].astype(float);V[NUM]=V[NUM].astype(float)
    family=spec['family'];params=spec['params']
    classes={'Null':DummyClassifier,'LogisticRegression':LogisticRegression,'PCA_Logistic':LogisticRegression,'LinearSVC':LinearSVC,'RBF_SVC':SVC,'MLP':MLPClassifier,'DecisionTree':DecisionTreeClassifier,'RandomForest':RandomForestClassifier,'KNN':KNeighborsClassifier,'GradientBoosting':GradientBoostingClassifier}
    if family=='XGBoost':
        from xgboost import XGBClassifier
        classes[family]=XGBClassifier
    clf=classes[family](**params)
    steps=[('preprocess',preprocessing(spec['representation']!='primary'))]
    if family in ['MLP','GradientBoosting','PCA_Logistic']:
        steps.append(('dense',FunctionTransformer(dense)))
    if family=='PCA_Logistic' and spec['components'] is not None:
        steps.append(('pca',PCA(n_components=spec['components'],svd_solver='full')))
    steps.append(('classifier',clf));model=Pipeline(steps)
    result={'spec':spec,'context':context(),'status':'complete','training_years':[2024],'validation_years':[2025],
            'training_rows':len(X),'validation_rows':len(V),'sampling':None,'fit_includes_preprocessing':True,
            'classification_threshold':'estimator predict default; no calibration or threshold tuning',
            'seed':params.get('random_state'),'matrix_axes':{'rows':'actual','columns':'predicted','class_order':[0,1]},
            'dense_memory_estimate':{'train_float64_bytes':len(X)*224*8,'validation_float64_bytes':len(V)*224*8,'allowance_for_four_copies_bytes':4*(len(X)+len(V))*224*8,'note':'Full-cohort 224-column representation; under 320 MiB for four copies. PCA is centered full SVD; no TruncatedSVD.'}}
    with warnings.catch_warnings(record=True) as caught,config_context(working_memory=128):
        warnings.simplefilter('always');start=time.perf_counter();model.fit(X,y);result['fit_seconds']=time.perf_counter()-start
        start=time.perf_counter();pred=model.predict(X);result['train_predict_seconds']=time.perf_counter()-start;result['training']=metrics(y,pred)
        start=time.perf_counter();pred=model.predict(V);result['validation_predict_seconds']=time.perf_counter()-start;result['validation']=metrics(v,pred)
    result['warnings']=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
    pre=model.named_steps['preprocess'];result['encoded_columns']=len(pre.get_feature_names_out());result['estimator_parameters']=clf.get_params()
    result['preprocessing_parameters']={'numeric':NUM,'categorical':CAT,'imputation':'training median','scaling':'training StandardScaler','one_hot':'training categories; unknown ignore','representation':spec['representation']}
    for name in ['n_iter_','loss_','loss_curve_','fit_status_','_gamma']:
        if hasattr(clf,name):
            val=getattr(clf,name);result[name]=val.tolist() if isinstance(val,np.ndarray) else val
    result['convergence_warning']=any(w['category']=='ConvergenceWarning' for w in result['warnings'])
    if 'pca' in model.named_steps:
        p=model.named_steps['pca'];result['explained_variance_ratio']=p.explained_variance_ratio_.tolist();result['cumulative_explained_variance']=np.cumsum(p.explained_variance_ratio_).tolist();result['pca_centered']=True
    return clean_json(result)

def run():
    RESULTS.mkdir(parents=True,exist_ok=True);specs=plan();ctx=context()
    (RESULTS/'approved_plan_Gechleng_Lim.json').write_text(json.dumps({'specs':specs,'context':ctx,'selection_rule':'failure F1, then accuracy, then simplicity where meaningful; advisory only; established after historical four-model review','thresholds':'default','budget_seconds_per_candidate':BUDGET,'early_stopping':'not used; all candidates fit only 2024; no internal preprocessing separation issue','gamma_design':'At C=1, compare scale with fixed 0.001 and 0.1; chosen before new scores','priority':'SVM, MLP, PCA, bounded historical reproduction, sensitivity, boosting','historical_evidence':'unchanged notebook and prior review packet','validation_grid_maxima':'not unbiased generalization estimates'},indent=2)+'\n')
    pilot_failed=False
    for spec in specs:
        path=RESULTS/(spec['id']+'.json')
        if path.exists():
            prior=json.loads(path.read_text())
            if prior.get('spec')==json.loads(json.dumps(spec)) and prior.get('context')==ctx:
                print('RESUME',spec['id'],prior['status'],flush=True);continue
        if pilot_failed and spec['family']=='RBF_SVC':
            record={'spec':spec,'context':ctx,'status':'skipped','reason':'full-cohort RBF pilot exceeded candidate budget; no sampled comparison silently substituted'}
        else:
            print('START',spec['id'],spec['params'],spec['representation'],flush=True)
            try:
                p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',json.dumps(spec)],capture_output=True,text=True,timeout=BUDGET)
                record=json.loads(p.stdout) if p.returncode==0 else {'spec':spec,'context':ctx,'status':'failed','stderr':p.stderr,'stdout':p.stdout}
            except subprocess.TimeoutExpired:
                record={'spec':spec,'context':ctx,'status':'timeout','budget_seconds':BUDGET}
                if spec['family']=='RBF_SVC' and spec['params']['C']==.1:pilot_failed=True
        path.write_text(json.dumps(record,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False)+'\n')
        print('DONE',spec['id'],record['status'],'F1',record.get('validation',{}).get('failure_f1'),'fit_s',record.get('fit_seconds'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--worker');args=parser.parse_args()
    if args.worker:
        try:print(json.dumps(worker(json.loads(args.worker)),default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False))
        except Exception:traceback.print_exc();sys.exit(1)
    elif args.run:run()
    else:print(json.dumps(plan(),indent=2))
