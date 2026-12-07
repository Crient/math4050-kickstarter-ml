"""Gechleng Lim: bounded MLP follow-up, immutable freeze, then reused benchmark.

Commands in order: --duration, --freeze, --benchmark. Never runs notebook Run All.
Old validation records are read-only. Benchmark workers verify the freeze before fitting.
"""
from math4050_experiments_Gechleng_Lim import *
from math4050_local_runtime_Gechleng_Lim import local_environment
from datetime import datetime,timezone
BASE=ROOT/'data/math4050/final_Gechleng_Lim'
DURATION=BASE/'mlp_duration';BENCH=BASE/'benchmark'
FREEZE=BASE/'configuration_freeze_Gechleng_Lim.json'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean_json(value),indent=2,allow_nan=False)+'\n')
def load(p):return json.loads(Path(p).read_text())
def event(kind,**kw):
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'events_Gechleng_Lim.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=kind,**kw))+'\n')

def build(spec):
    f=spec['family'];p=spec['params'];classes={'Null':DummyClassifier,'LogisticRegression':LogisticRegression,'PCA_Logistic':LogisticRegression,'LinearSVC':LinearSVC,'RBF_SVC':SVC,'MLP':MLPClassifier,'DecisionTree':DecisionTreeClassifier,'RandomForest':RandomForestClassifier,'KNN':KNeighborsClassifier,'GradientBoosting':GradientBoostingClassifier}
    if f=='XGBoost':
        from xgboost import XGBClassifier
        classes[f]=XGBClassifier
    clf=classes[f](**p);steps=[('preprocess',preprocessing(spec['representation']!='primary'))]
    if f in ['MLP','GradientBoosting','PCA_Logistic']:steps.append(('dense',FunctionTransformer(dense)))
    if f=='PCA_Logistic' and spec.get('components') is not None:steps.append(('pca',PCA(n_components=spec['components'],svd_solver='full')))
    steps.append(('classifier',clf));return Pipeline(steps)

def verify_freeze():
    expected=FREEZE.with_suffix('.sha256').read_text().split()[0]
    if digest(FREEZE)!=expected:raise ValueError('Freeze hash mismatch')
    f=load(FREEZE)
    for path,h in f['source_hashes'].items():
        if digest(ROOT/path)!=h:raise ValueError('Frozen source changed: '+path)
    for path,h in f['dataset_hashes'].items():
        if digest(ROOT/path)!=h:raise ValueError('Frozen dataset changed')
    if context()['versions']!=f['versions']:raise ValueError('Frozen package versions changed')
    return f,expected

def execute(spec,phase):
    freeze_hash=None
    if phase=='benchmark':
        frozen,freeze_hash=verify_freeze()
        item=next(i for i in frozen['unique_models'] if i['spec']==spec)
        event('benchmark_worker_authorized',id=spec['id'],freeze_sha256=freeze_hash)
    _,frame=load_math_campaigns(ROOT)
    tr=frame.loc[frame.launch_year.isin([2024,2025]) if phase=='benchmark' else frame.launch_year.eq(2024)]
    va=frame.loc[frame.launch_year.eq(2026 if phase=='benchmark' else 2025)]
    X=tr[MATH_FEATURES].copy();V=va[MATH_FEATURES].copy();y=tr.success;v=va.success
    X[NUM]=X[NUM].astype(float);V[NUM]=V[NUM].astype(float)
    model=build(spec);clf=model.named_steps['classifier']
    if phase=='benchmark' and clean_json(clf.get_params())!=item['exact_estimator_parameters']:raise ValueError('Frozen parameters changed')
    r={'spec':spec,'phase':phase,'status':'complete','freeze_sha256':freeze_hash,'context':context(),'final_source_sha256':digest(__file__),
       'training_years':[2024,2025] if phase=='benchmark' else [2024],'evaluation_year':2026 if phase=='benchmark' else 2025,
       'training_rows':len(X),'evaluation_rows':len(V),'matrix_axes':{'rows':'actual','columns':'predicted','labels':[0,1]},'threshold':'estimator predict default','sampling':None}
    with warnings.catch_warnings(record=True) as caught,config_context(working_memory=128):
        warnings.simplefilter('always');t=time.perf_counter();model.fit(X,y);r['fit_seconds']=time.perf_counter()-t
        t=time.perf_counter();p=model.predict(X);r['training_predict_seconds']=time.perf_counter()-t;r['training']=metrics(y,p)
        t=time.perf_counter();p=model.predict(V);r['evaluation_predict_seconds']=time.perf_counter()-t;r['benchmark' if phase=='benchmark' else 'validation']=metrics(v,p)
    r['warnings']=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
    r['convergence_warning']=any(w['category']=='ConvergenceWarning' for w in r['warnings']);r['exact_estimator_parameters']=clf.get_params()
    pre=model.named_steps['preprocess'];r['encoded_columns']=len(pre.get_feature_names_out());r['encoder_category_counts']=[len(c) for c in pre.named_transformers_['categorical'].categories_]
    r['unknown_evaluation_categories']={field:sorted(set(V[field])-set(X[field])) for field in CAT};r['dense_float64_input_bytes']=(len(X)+len(V))*r['encoded_columns']*8
    r['preprocessing_fit_rows']=len(X);r['numeric_imputer_statistics']=pre.named_transformers_['numeric'].named_steps['impute'].statistics_.tolist()
    for k in ['n_iter_','loss_curve_','loss_','fit_status_','_gamma']:
        if hasattr(clf,k):r[k]=getattr(clf,k)
    if 'pca' in model.named_steps:
        p=model.named_steps['pca'];r.update(pca_centered=True,pca_mean=p.mean_.tolist(),explained_variance=p.explained_variance_.tolist(),explained_variance_ratio=p.explained_variance_ratio_.tolist(),cumulative_explained_variance=np.cumsum(p.explained_variance_ratio_).tolist())
    return clean_json(r)

def child(spec,phase,path):
    env,_=local_environment();p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',json.dumps(spec),'--phase',phase],capture_output=True,text=True,env=env,timeout=600)
    if p.returncode:raise RuntimeError(p.stderr)
    r=json.loads(p.stdout);write(path,r);return r

def duration():
    if FREEZE.exists():raise ValueError('Freeze already exists; no further selection allowed')
    base=load(RESULTS/'MLP_09.json')
    for budget in [50,100,200,400]:
        path=DURATION/(str(budget)+'.json')
        if path.exists():continue
        if budget==200:
            r=dict(base);r['evidence_reused_from']=str((RESULTS/'MLP_09.json').relative_to(ROOT));r['source_record_sha256']=digest(RESULTS/'MLP_09.json');write(path,r)
        else:
            spec=json.loads(json.dumps(base['spec']));spec['id']='MLP_duration_'+str(budget);spec['params']['max_iter']=budget
            r=child(spec,'validation',path)
        print('MLP',budget,r['validation']['failure_f1'],r.get('n_iter_'),flush=True)
    rows=[load(DURATION/(str(k)+'.json')) for k in [50,100,200,400]]
    best=sorted(rows,key=lambda r:(-r['validation']['failure_f1'],-r['validation']['accuracy'],r['spec']['params']['max_iter']))[0]
    write(DURATION/'selection_Gechleng_Lim.json',{'selected_budget':best['spec']['params']['max_iter'],'rule':'validation failure F1, accuracy, smaller epoch budget for exact ties','source_id':best['spec']['id'],'finite_optimizer_budget':True,'record':best})

def freeze():
    if FREEZE.exists():verify_freeze();print('Existing immutable freeze verified');return
    selected=load(DURATION/'selection_Gechleng_Lim.json')['record'];recs=load(RESULTS/'candidate_recommendations_Gechleng_Lim.json')
    unique=[];groups={};cache={}
    def add(name,r,group):
        s=json.loads(json.dumps(r['spec']));key=json.dumps({k:v for k,v in s.items() if k!='id'},sort_keys=True)
        if key not in cache:
            s['id']='frozen_'+str(len(unique)).zfill(2);cache[key]=s['id']
            unique.append({'spec':s,'exact_estimator_parameters':r.get('estimator_parameters',r.get('exact_estimator_parameters')),'selection_source_id':r['spec']['id'],'validation_metrics':r['validation']})
        groups.setdefault(group,[]).append({'label':name,'id':cache[key]})
    for rec in recs:
        if rec['classifier']=='PCA_Logistic':continue
        r=selected if rec['classifier']=='MLP' else load(RESULTS/(rec['id']+'.json'))
        add(rec['classifier'],r,'null' if rec['classifier']=='Null' else 'primary')
    for original_id,log_id,label in [('LinearSVC_02','LinearSVC_44','LinearSVC C=1'),('RBF_SVC_05','RBF_SVC_45','RBF SVC C=1 gamma=scale'),('KNN_40','KNN_46','KNN k=5'),('KNN_41','KNN_47','KNN k=15')]:
        add(label+' original',load(RESULTS/(original_id+'.json')),'sensitivity');add(label+' log1p',load(RESULTS/(log_id+'.json')),'sensitivity')
    for id,label in [('PCA_matched_no_reduction','Logistic C=1 no PCA'),('PCA_Logistic_19','Logistic C=1 PCA100')]:add(label,load(RESULTS/(id+'.json')),'pca')
    sources=['code/math4050_final_Gechleng_Lim.py','code/math4050_experiments_Gechleng_Lim.py','code/math4050_data_Gechleng_Lim.py','code/math4050_local_runtime_Gechleng_Lim.py','code/kickstarter.py']
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'authorization':'User attachment final phases A-G; before any new 2026 predictions',
       'selection_rule':'2025 failure F1, then accuracy, then meaningful simplicity; rule established after initial four-model review; default thresholds',
       'selection_evidence':'Only preserved 2024-training/2025-validation records and bounded MLP-duration follow-up; no new 2026 metrics used',
       'benchmark_status_at_freeze':'Not started; reused 2026 benchmark, previously inspected in DATA3125','primary_validation_leader_before_followup':'RandomForest',
       'preprocessing':{'features':MATH_FEATURES,'numeric':NUM,'categorical':CAT,'steps':'training median, StandardScaler, OneHotEncoder unknown ignore','sensitivity':'log1p goal and age only, before scaling','PCA':'centered full SVD; dense; matched LogisticRegression C=1','fit_scope_final':'2024–2025 only; refit PCA and encoder; recompute dimension/variance'},
       'versions':context()['versions'],'python':sys.version.split()[0],'source_hashes':{p:digest(ROOT/p) for p in sources},'dataset_hashes':{p:digest(ROOT/p) for p in ['data/kickstarter_cleaned_2024_2026.csv','data/math4050_campaign_features.csv']},
       'groups':groups,'unique_models':unique,'mlp_selection':load(DURATION/'selection_Gechleng_Lim.json'),'no_post_benchmark_tuning':True}
    write(FREEZE,manifest);h=digest(FREEZE);FREEZE.with_suffix('.sha256').write_text(h+'  '+FREEZE.name+'\n');event('freeze_saved',sha256=h);verify_freeze();print('FROZEN',h,len(unique),'unique models',flush=True)

def benchmark():
    manifest,h=verify_freeze()
    for item in manifest['unique_models']:
        s=item['spec'];path=BENCH/(s['id']+'.json')
        if path.exists():
            r=load(path)
            if r['freeze_sha256']!=h or r['spec']!=s:raise ValueError('Prior benchmark mismatch')
            continue
        print('BENCHMARK',s['id'],s['family'],s['representation'],flush=True);r=child(s,'benchmark',path)
        print('DONE',s['id'],r['benchmark']['failure_f1'],flush=True)
    event('benchmark_complete',freeze_sha256=h)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--duration',action='store_true');parser.add_argument('--freeze',action='store_true');parser.add_argument('--benchmark',action='store_true');parser.add_argument('--worker');parser.add_argument('--phase',choices=['validation','benchmark'],default='validation');args=parser.parse_args()
    if args.worker:print(json.dumps(execute(json.loads(args.worker),args.phase),allow_nan=False))
    elif args.duration:duration()
    elif args.freeze:freeze()
    elif args.benchmark:benchmark()
