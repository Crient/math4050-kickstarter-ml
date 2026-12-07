"""Gechleng Lim: summarize saved validation records; no fitting or benchmark scoring."""
from pathlib import Path
import json,hashlib,html,base64,sys,zipfile,os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".cache/matplotlib"))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math4050_data_Gechleng_Lim import ROOT,load_math_campaigns

RESULTS=ROOT/'data/math4050/validation_Gechleng_Lim'
FIGURES=ROOT/'visualizations/math4050/validation_Gechleng_Lim'
REVIEW=ROOT/'reviews/Gechleng_Lim_training_validation'
FAMILIES=['Null','LogisticRegression','DecisionTree','RandomForest','KNN','LinearSVC','RBF_SVC','MLP','PCA_Logistic','GradientBoosting','XGBoost']

def read_records():
    plan=json.loads((RESULTS/'approved_plan_Gechleng_Lim.json').read_text())
    return [json.loads((RESULTS/(s['id']+'.json')).read_text()) for s in plan['specs'] if (RESULTS/(s['id']+'.json')).exists()]

def comparison_table(records=None):
    rows=[]
    for r in records if records is not None else read_records():
        s=r['spec'];row={'id':s['id'],'family':s['family'],'representation':s['representation'],'parameters':json.dumps(s['params'],sort_keys=True),'components':s.get('components'),'status':r['status']}
        if r['status']=='complete':
            for split in ['training','validation']:
                for key,value in r[split].items():
                    if key!='confusion_matrix':row[split+'_'+key]=value
                row[split+'_confusion_matrix']=json.dumps(r[split]['confusion_matrix'])
            row.update(fit_seconds=r['fit_seconds'],train_predict_seconds=r['train_predict_seconds'],validation_predict_seconds=r['validation_predict_seconds'],warning_count=len(r['warnings']),convergence_warning=r['convergence_warning'],encoded_columns=r['encoded_columns'])
            row['cumulative_explained_variance']=r.get('cumulative_explained_variance',[None])[-1]
        rows.append(row)
    return pd.DataFrame(rows)

def simple(r):
    s=r['spec'];p=s['params'];f=s['family']
    if f in ['LogisticRegression','LinearSVC','RBF_SVC']:return (0 if f=='LinearSVC' else 1,p.get('C',1))
    if f in ['DecisionTree','RandomForest','GradientBoosting','XGBoost']:return (p.get('max_depth') or 99999,p.get('n_estimators',1))
    if f=='KNN':return (-p['n_neighbors'],)
    if f=='MLP':
        a=p['hidden_layer_sizes'];return (len(a),sum(a),-p['alpha'])
    return (s.get('components') or 99999,)

def recommendations(records):
    result=[]
    for f in ['Null','LogisticRegression','DecisionTree','RandomForest','KNN','SVM','MLP','GradientBoosting','XGBoost','PCA_Logistic']:
        group=[r for r in records if r['status']=='complete' and r['spec']['representation']=='primary' and (r['spec']['family'] in ['LinearSVC','RBF_SVC'] if f=='SVM' else r['spec']['family']==f)]
        if f=='PCA_Logistic':group=[r for r in group if r['spec'].get('components') is not None]
        if not group:continue
        r=sorted(group,key=lambda r:(-r['validation']['failure_f1'],-r['validation']['accuracy'],simple(r)))[0]
        result.append({'classifier':f,'id':r['spec']['id'],'family':r['spec']['family'],'parameters':r['spec']['params'],'components':r['spec'].get('components'),'validation':r['validation'],'convergence_warning':r['convergence_warning'],'status':'candidate for user review; not frozen'})
    return result

def label(r):
    p=r['spec']['params'];f=r['spec']['family']
    if f=='Null':return 'most frequent'
    if f in ['LinearSVC','RBF_SVC','LogisticRegression']:return 'C='+str(p['C'])+('\nγ='+str(p['gamma']) if 'gamma' in p else '')
    if f in ['DecisionTree','RandomForest']:return 'depth='+str(p['max_depth'])
    if f=='KNN':return 'k='+str(p['n_neighbors'])
    if f=='MLP':return str(tuple(p['hidden_layer_sizes']))+'\nα='+str(p['alpha'])
    if f=='PCA_Logistic':return str(r['spec'].get('components') or 'no PCA')
    return f"d={p['max_depth']}, n={p['n_estimators']}\nη={p['learning_rate']}"+(f", λ={p['reg_lambda']}" if f=='XGBoost' else '')

def generate():
    FIGURES.mkdir(parents=True,exist_ok=True);REVIEW.mkdir(parents=True,exist_ok=True)
    records=read_records();table=comparison_table(records);recs=recommendations(records)
    table.to_json(RESULTS/'comparison_table_Gechleng_Lim.json',orient='records',indent=2)
    (RESULTS/'candidate_recommendations_Gechleng_Lim.json').write_text(json.dumps(recs,indent=2)+'\n')
    plot_paths=[]
    for family in FAMILIES:
        group=[r for r in records if r['status']=='complete' and r['spec']['family']==family and r['spec']['representation']=='primary']
        if not group:continue
        fig,axes=plt.subplots(1,2,figsize=(max(10,len(group)*1.4),4.8),layout='constrained')
        x=np.arange(len(group))
        for ax,metric in zip(axes,['accuracy','failure_f1']):
            for split,name in [('training','2024 training (resubstitution)'),('validation','2025 validation')]:ax.plot(x,[r[split][metric] for r in group],marker='o',label=name)
            ax.set(xticks=x,xticklabels=[label(r) for r in group],ylabel=metric,ylim=(0,1.03),xlabel='Tested configurations (categorical positions)');ax.tick_params(axis='x',labelrotation=35);ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle(family+' — primary preprocessing; full cohort')
        p=FIGURES/(family+'_complexity_Gechleng_Lim.png');fig.savefig(p,dpi=150);plt.close(fig);plot_paths.append(p)
    mlps=[r for r in records if r['status']=='complete' and r['spec']['family']=='MLP']
    if mlps:
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for r in mlps:ax.plot(range(1,len(r['loss_curve_'])+1),r['loss_curve_'],label=label(r).replace('\n',' '))
        ax.set(xlabel='Training epoch',ylabel='Training loss',title='MLP training loss (no early stopping / no validation loss fit)');ax.legend(fontsize=8);ax.grid(alpha=.2)
        p=FIGURES/'MLP_loss_Gechleng_Lim.png';fig.savefig(p,dpi=150);plt.close(fig);plot_paths.append(p)
    pcas=[r for r in records if r['status']=='complete' and r['spec']['family']=='PCA_Logistic' and r['spec'].get('components') is not None]
    if pcas:
        r=max(pcas,key=lambda r:r['spec']['components']);fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        ax.plot(range(1,len(r['cumulative_explained_variance'])+1),r['cumulative_explained_variance']);ax.set(xlabel='Centered PCA components',ylabel='Cumulative explained variance',ylim=(0,1.01),title='Training-fitted PCA: variance retained is not predictive performance');ax.grid(alpha=.2)
        p=FIGURES/'PCA_variance_Gechleng_Lim.png';fig.savefig(p,dpi=150);plt.close(fig);plot_paths.append(p)
    sensitivity=[r for r in records if r['status']=='complete' and r['spec']['representation']!='primary']
    if sensitivity:
        pairs=[]
        for r in sensitivity:
            match=next((a for a in records if a['status']=='complete' and a['spec']['representation']=='primary' and a['spec']['family']==r['spec']['family'] and a['spec']['params']==r['spec']['params']),None)
            if match:pairs.append({'family':r['spec']['family'],'params':r['spec']['params'],'primary_id':match['spec']['id'],'log_id':r['spec']['id'],'primary_validation':match['validation'],'log_validation':r['validation']})
        (RESULTS/'log1p_sensitivity_Gechleng_Lim.json').write_text(json.dumps(pairs,indent=2)+'\n')
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained');x=np.arange(len(pairs));w=.35
        for shift,key,name in [(-w/2,'primary_validation','Primary'),(w/2,'log_validation','log1p goal/age sensitivity')]:ax.bar(x+shift,[p[key]['failure_f1'] for p in pairs],w,label=name)
        ax.set(xticks=x,xticklabels=[(p['family']+' C='+str(p['params']['C']) if 'C' in p['params'] else 'KNN k='+str(p['params']['n_neighbors'])) for p in pairs],ylabel='2025 failure F1',ylim=(0,1),title='Matched sensitivity (separate from primary comparison)');ax.tick_params(axis='x',labelrotation=0,labelsize=10);ax.legend();
        p=FIGURES/'log1p_sensitivity_Gechleng_Lim.png';fig.savefig(p,dpi=150);plt.close(fig);plot_paths.append(p)
    # Per-candidate matrices are all in JSON; show candidate recommendations as heatmaps.
    fig,axes=plt.subplots(2,5,figsize=(17,7),layout='constrained')
    for ax,r in zip(axes.flat,recs):
        cm=np.array(r['validation']['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set(title=r['classifier'],xticks=[0,1],yticks=[0,1],xlabel='Predicted [0,1]',ylabel='Actual [0,1]')
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
    for ax in list(axes.flat)[len(recs):]:ax.axis('off')
    fig.suptitle('2025 candidate matrices — recommendations subject to approval')
    p=FIGURES/'candidate_confusion_matrices_Gechleng_Lim.png';fig.savefig(p,dpi=150);plt.close(fig);plot_paths.append(p)
    findings=[
      'Selection rule: failure F1, accuracy, then meaningful simplicity for exact ties; established after reviewing historical first-four results. Recommendations are provisional. Default thresholds retained; no probability calibration, final freeze or 2026 evaluation.',
      'All primary fits use all 20,581 campaigns from 2024 and compare against all 25,706 campaigns from 2025. No sampling, cross-validation or early stopping. Preprocessing is learned inside each candidate pipeline from 2024 only.',
      'LinearSVC uses squared-hinge loss and its own regularization formulation, whereas RBF SVC is kernel C-SVC. C values across these formulations are not identical measures of complexity.',
      'PCA uses actual centered full-SVD PCA on the dense version of the same training-fitted representation. Compare C=1 Logistic Regression against the matched no-PCA control, not a differently tuned Logistic Regression. PCA optimizes feature variance, not failure F1.',
      'MLP uses Adam, fixed seed 42, at most 200 epochs and training-loss stopping tolerance. Convergence warnings/iteration counts/loss curves are saved. A capped or warned candidate requires convergence review; a grid maximum is not automatically reliable.',
      'Historical notebook outputs and old review packet are unchanged. New reproduction includes complete metrics/timings and uses two workers for forests/KNN instead of the old four; these are new measurements, never retroactively historical runtime.',
      'KNN training scores are resubstitution with self-neighbors. Perfect training scores for k=1 or deep trees/forests do not demonstrate generalization. Observed year gaps are not a formal bias–variance decomposition.',
      'Repeated comparison against 2025 makes grid maxima optimistic; the primary rule was specified after historical review. This is disclosed rather than represented as prospective untouched selection.',
      'Snapshot predictor availability at launch remains unverified; post-launch text edits, uneven sampling, cutoff eligibility, conflicting records and 762 retained durations over 60 days remain limitations. No causal, profitability, customer-demand or deployment claims.',
      'log1p goal/age runs are separately labeled matched sensitivity experiments; they never replace the primary representation or influence the primary recommendation table.',
    ]
    stats={'planned':len(json.loads((RESULTS/'approved_plan_Gechleng_Lim.json').read_text())['specs']),'recorded':len(records),'complete':sum(r['status']=='complete' for r in records),'failures':[{'id':r['spec']['id'],'status':r['status'],'reason':r.get('stderr',r.get('reason','budget exceeded'))} for r in records if r['status']!='complete'],'convergence_warning_ids':[r['spec']['id'] for r in records if r.get('convergence_warning')],'total_fit_seconds':sum(r.get('fit_seconds',0) for r in records),'total_predict_seconds':sum(r.get('train_predict_seconds',0)+r.get('validation_predict_seconds',0) for r in records),'observations':findings}
    (REVIEW/'technical_observations_Gechleng_Lim.json').write_text(json.dumps(stats,indent=2)+'\n')
    rec_table=pd.DataFrame([{'classifier':r['classifier'],'id':r['id'],'F1':r['validation']['failure_f1'],'accuracy':r['validation']['accuracy'],'precision':r['validation']['failure_precision'],'recall':r['validation']['failure_recall'],'missed_failures':r['validation']['missed_failures'],'convergence_warning':r['convergence_warning'],'params':json.dumps(r['parameters']),'PCA_components':r['components']} for r in recs])
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Gechleng Lim MATH4050 validation evidence</title><style>body{font:16px/1.55 system-ui;margin:30px;color:#203045}h1,h2{color:#173d66}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ddd;white-space:nowrap}img{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}.note{background:#fff5db;padding:15px}</style><h1>Gechleng Lim — 2024/2025 validation evidence</h1><p class="note">Technical review packet, not the final report. Recommendations require approval. Student interpretations remain pending. No 2026 evaluation.</p>'
    doc+='<pre>'+html.escape(json.dumps({k:v for k,v in stats.items() if k!='observations'},indent=2))+'</pre><h2>Candidate recommendations</h2><div class="scroll">'+rec_table.to_html(index=False,float_format=lambda x:f'{x:.6f}')+'</div><h2>Technical observations</h2><ul>'+''.join('<li>'+html.escape(t)+'</li>' for t in findings)+'</ul><h2>Complete training/validation table</h2><div class="scroll">'+table.to_html(index=False,float_format=lambda x:f'{x:.6f}')+'</div><h2>Plots</h2>'
    for p in plot_paths:doc+='<h3>'+html.escape(p.stem)+'</h3><img alt="'+html.escape(p.stem)+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
    doc=doc.replace('<h2>Complete training/validation table</h2>', '<h2>Additional reproducibility and sensitivity findings</h2>'+"<ul>\n<li>Historical reproduction: 22 of 23 sweep rows match all saved metrics at four decimals. Logistic Regression C=10 differs slightly: historical validation failure F1 0.6225 versus new 0.6234. Both versions remain preserved; historical fitted objects and iteration counts are unavailable, so the cause is not established. A separate controlled repeatability check is saved under reproducibility_checks; it is not a new grid candidate.</li>\n<li>Primary LinearSVC C=1 validation F1 is 0.6147; its matched log1p sensitivity is 0.6733. RBF C=1 changes from 0.6102 to 0.6690. KNN k=5 changes from 0.5389 to 0.5915, and k=15 from 0.5287 to 0.5943. These findings are separate from primary selection and require review before any representation change.</li>\n<li>PCA 100 components retains 98.01% of training variance but has validation F1 0.6120, versus 0.6202 for the same dense C=1 Logistic Regression without PCA. Retaining more feature variance does not imply a predictive improvement.</li>\n<li>All six MLP runs reached the 200-epoch cap with convergence warnings. Their training losses continued to decrease; the provisional MLP candidate should not be frozen without reviewing convergence and optimization limits.</li>\n<li>XGBoost import initially failed because macOS could not find OpenMP. Successful retries use the local launcher and sklearn's bundled runtime; initial errors, library path/hash and all successful records remain available. No system package was installed. Sparse input is retained for XGBoost; sparse absent entries have XGBoost missing-branch semantics, a representation implementation detail to acknowledge.</li>\n</ul>"+'<h2>Complete training/validation table</h2>')
    (REVIEW/'index_Gechleng_Lim.html').write_text(doc+'</html>')
    print(json.dumps(stats,indent=2))

if __name__=='__main__':generate()
