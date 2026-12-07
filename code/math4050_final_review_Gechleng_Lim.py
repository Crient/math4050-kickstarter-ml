"""Gechleng Lim: final frozen-results tables and figures, no model fitting."""
from math4050_validation_review_Gechleng_Lim import *
from math4050_final_Gechleng_Lim import BASE,DURATION,BENCH,FREEZE,verify_freeze,load
FINAL_FIG=ROOT/'visualizations/math4050/final_Gechleng_Lim'
FINAL_REVIEW=ROOT/'reviews/Gechleng_Lim_final_computational'

def final_table(group):
    frozen,h=verify_freeze();rows=[]
    null=load(BENCH/(frozen['groups']['null'][0]['id']+'.json'))['benchmark']
    for entry in frozen['groups'][group]:
        r=load(BENCH/(entry['id']+'.json'));row={'label':entry['label'],'id':entry['id'],'family':r['spec']['family'],'representation':r['spec']['representation'],'params':json.dumps(r['spec']['params']),'components':r['spec'].get('components'),'fit_seconds':r['fit_seconds'],'training_predict_seconds':r['training_predict_seconds'],'benchmark_predict_seconds':r['evaluation_predict_seconds'],'encoded_columns':r['encoded_columns'],'convergence_warning':r['convergence_warning'],'freeze_sha256':h}
        for split in ['training','benchmark']:
            for k,v in r[split].items():row[split+'_'+k]=json.dumps(v) if k=='confusion_matrix' else v
        row['benchmark_accuracy_improvement_over_null']=r['benchmark']['accuracy']-null['accuracy'];row['benchmark_error_reduction_over_null']=null['classification_error_rate']-r['benchmark']['classification_error_rate'];row['benchmark_failure_F1_improvement_over_null']=r['benchmark']['failure_f1']-null['failure_f1']
        rows.append(row)
    return pd.DataFrame(rows)

def duration_table():
    rows=[]
    for budget in [50,100,200,400]:
        r=load(DURATION/(str(budget)+'.json'));rows.append({'max_iter':budget,'actual_iterations':r['n_iter_'],'train_F1':r['training']['failure_f1'],'validation_F1':r['validation']['failure_f1'],'train_accuracy':r['training']['accuracy'],'validation_accuracy':r['validation']['accuracy'],'convergence_warning':r['convergence_warning'],'fit_seconds':r['fit_seconds'],'reused_evidence':budget==200})
    return pd.DataFrame(rows)

def generate_final():
    frozen,h=verify_freeze();FINAL_FIG.mkdir(parents=True,exist_ok=True);FINAL_REVIEW.mkdir(parents=True,exist_ok=True)
    tables={g:final_table(g) for g in ['primary','null','sensitivity','pca']}
    for g,t in tables.items():t.to_json(BASE/(g+'_comparison_Gechleng_Lim.json'),orient='records',indent=2)
    duration_table().to_json(DURATION/'comparison_Gechleng_Lim.json',orient='records',indent=2)
    figures=[]
    def save(fig,name):
        p=FINAL_FIG/(name+'_Gechleng_Lim.png');fig.savefig(p,dpi=150);plt.close(fig);figures.append(p)
    primary=pd.concat([tables['null'],tables['primary']],ignore_index=True)
    fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained');x=np.arange(len(primary))
    for ax,metric in zip(axes,['accuracy','classification_error_rate','failure_f1']):
        ax.bar(x,primary['benchmark_'+metric]);ax.set(xticks=x,xticklabels=primary.label,ylabel=metric,ylim=(0,1),title='Reused 2026 benchmark');ax.tick_params(axis='x',labelrotation=65);ax.grid(axis='y',alpha=.2)
    save(fig,'primary_metrics')
    fig,axes=plt.subplots(3,3,figsize=(13,12),layout='constrained')
    for ax,(_,row) in zip(axes.flat,primary.iterrows()):
        cm=np.array(json.loads(row.benchmark_confusion_matrix));ax.imshow(cm,cmap='Blues');ax.set(title=row.label,xticks=[0,1],yticks=[0,1],xlabel='Predicted [0,1]',ylabel='Actual [0,1]')
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
    fig.suptitle('Frozen primary classifiers and Null Model — reused 2026 benchmark');save(fig,'primary_confusion_matrices')
    for group in ['sensitivity','pca']:
        t=tables[group];fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
        for ax,metric in zip(axes,['accuracy','failure_f1']):
            ax.bar(np.arange(len(t)),t['benchmark_'+metric]);ax.set(xticks=np.arange(len(t)),xticklabels=t.label,ylabel=metric,ylim=(0,1));ax.tick_params(axis='x',labelrotation=55)
        fig.suptitle(group+' — separately frozen comparison, reused 2026 benchmark');save(fig,group+'_comparison')
        # Every sensitivity/PCA matrix is in the ledger; also show all in figures.
        fig,axes=plt.subplots(2,4 if group=='sensitivity' else 1,figsize=(16,8) if group=='sensitivity' else (6,9),squeeze=False,layout='constrained')
        for ax,(_,row) in zip(axes.flat,t.iterrows()):
            cm=np.array(json.loads(row.benchmark_confusion_matrix));ax.imshow(cm,cmap='Blues');ax.set(title=row.label,xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual')
            for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
        save(fig,group+'_confusion_matrices')
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');d=duration_table()
    for split in ['train','validation']:axes[0].plot(d.max_iter,d[split+'_F1'],marker='o',label=split)
    axes[0].set(xlabel='Maximum epochs',ylabel='Failure F1',title='2024/2025 duration selection (before freeze)');axes[0].legend()
    for b in [50,100,200,400]:
        r=load(DURATION/(str(b)+'.json'));axes[1].plot(range(1,len(r['loss_curve_'])+1),r['loss_curve_'],label=str(b))
    axes[1].set(xlabel='Epoch',ylabel='Training loss',title='MLP finite training budgets');axes[1].legend();save(fig,'MLP_duration')
    pca=next(load(BENCH/(i['spec']['id']+'.json')) for i in frozen['unique_models'] if i['spec'].get('components')==100)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot(range(1,101),pca['cumulative_explained_variance']);ax.set(xlabel='Centered PCA components',ylabel='Cumulative explained variance',title='PCA refitted on 2024–2025 (variance, not predictive objective)');save(fig,'PCA_refit_variance')
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');ax.bar(np.arange(len(primary)),primary.fit_seconds,label='Fit (includes preprocessing)');ax.bar(np.arange(len(primary)),primary.benchmark_predict_seconds,bottom=primary.fit_seconds,label='Benchmark prediction');ax.set(xticks=np.arange(len(primary)),xticklabels=primary.label,ylabel='Seconds',title='Frozen primary runtime; machine dependent');ax.tick_params(axis='x',labelrotation=45);ax.legend();save(fig,'runtime')
    findings={'freeze_sha256':h,'MLP_selected_budget':frozen['mlp_selection']['selected_budget'],'preprocessing_final_fit_rows':46287,'benchmark_rows':16788,'unique_refits':len(frozen['unique_models']),
      'model_records':[{'id':i['spec']['id'],'family':i['spec']['family'],'encoded_columns':load(BENCH/(i['spec']['id']+'.json'))['encoded_columns'],'warnings':load(BENCH/(i['spec']['id']+'.json'))['warnings']} for i in frozen['unique_models']],
      'limitations':['2026 is a reused evaluation benchmark already inspected in DATA3125; not untouched or prospective deployment evidence.','No configuration changes after benchmark; selection rule remains failure F1, accuracy and meaningful simplicity.','Rule established after historical first-four review. Repeated 2025 comparisons can be optimistic; observed gaps are not a formal bias–variance decomposition.','All MLP budgets are finite; convergence warnings and ongoing loss decline are optimizer limitations, not proof more epochs improve generalization.','Snapshot text/category availability at launch unverified; sample/cutoff exclusions, conflicting duplicates and 762 over-60-day durations remain.','Sparse XGBoost and LinearSVC formulations differ from other estimators. Timings depend on machine/thread settings.','Student interpretations, final report/code appendix and submission naming review remain pending.']}
    write=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n')
    write(FINAL_REVIEW/'technical_observations_Gechleng_Lim.json',findings)
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><title>Gechleng Lim final computational evidence</title><style>body{font:16px/1.6 system-ui;margin:30px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:7px;white-space:nowrap}.scroll{overflow:auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Gechleng Lim — frozen computational handoff</h1><p>2024/2025 validation selected designs; final refits use 2024–2025; 2026 is a reused evaluation benchmark. No post-benchmark tuning. Student interpretations remain pending.</p><pre>'+html.escape(json.dumps(findings,indent=2))+'</pre>'
    doc+='<h2>MLP duration follow-up (2025 validation)</h2>'+duration_table().to_html(index=False)
    for g,t in tables.items():doc+='<h2>'+g+'</h2><div class="scroll">'+t.to_html(index=False,float_format=lambda x:f'{x:.6f}')+'</div>'
    for p in figures:doc+='<h2>'+p.stem+'</h2><img alt="'+p.stem+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
    (FINAL_REVIEW/'index_Gechleng_Lim.html').write_text(doc+'</html>');print(json.dumps(findings,indent=2))

if __name__=='__main__':generate_final()
