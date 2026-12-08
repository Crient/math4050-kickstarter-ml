"""Gechleng Lim: final submission audit, never fits models or predicts outcomes."""
from pathlib import Path
import ast,hashlib,json,re
from math4050_data_Gechleng_Lim import ROOT,load_math_campaigns
from math4050_final_Gechleng_Lim import verify_freeze

REPORT_SHA = 'f9353890661ae364af16dfefbc3d70fca79019a6878bc494ea61208fa7c79025'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(publication_manifest=False):
    original,expanded=load_math_campaigns(ROOT)
    frozen,freeze_hash=verify_freeze()
    canonical=json.loads((ROOT/'code/03_math4050_model_comparison.ipynb').read_text())
    student=json.loads((ROOT/'code/MATH4050_Kickstarter_Gechleng_Lim.ipynb').read_text())
    import nbformat
    nbformat.validate(nbformat.from_dict(student))
    if len(student['cells'])!=130:raise ValueError('Expected 130 submission cells')
    if [c['id'] for c in canonical['cells']] != [c['id'] for c in student['cells']]:raise ValueError('Cell IDs or order changed')
    outputs=0
    for c,d in zip(canonical['cells'],student['cells']):
        if c['cell_type']=='code':
            if ast.dump(ast.parse(''.join(c['source'])))!=ast.dump(ast.parse(''.join(d['source']))):raise ValueError('Executable AST changed: '+c['id'])
            if c['outputs']!=d['outputs'] or c['execution_count']!=d['execution_count']:raise ValueError('Saved evidence changed: '+c['id'])
            if any(o['output_type']=='error' for o in d['outputs']):raise ValueError('Saved notebook error')
            outputs+=len(d['outputs'])
    if outputs!=88:raise ValueError('Expected 88 saved outputs')
    matrices=0
    for entry in frozen['unique_models']:
        r=json.loads((ROOT/'data/math4050/final_Gechleng_Lim/benchmark'/(entry['spec']['id']+'.json')).read_text())
        if r['spec']!=entry['spec'] or r['exact_estimator_parameters']!=entry['exact_estimator_parameters'] or r['freeze_sha256']!=freeze_hash:raise ValueError('Frozen configuration changed')
        for split,expected in [('training',[14438,31849]),('benchmark',[3979,12809])]:
            m=r[split];(a,b),(c,d)=m['confusion_matrix'];n=a+b+c+d
            if [a+b,c+d]!=expected:raise ValueError('Confusion matrix cohort mismatch')
            calculated={'accuracy':(a+d)/n,'classification_error_rate':(b+c)/n,'failure_precision':a/(a+c) if a+c else 0,'failure_recall':a/(a+b),'failure_f1':2*a/(2*a+b+c) if 2*a+b+c else 0}
            for name,value in calculated.items():
                if abs(m[name]-value)>1e-12:raise ValueError('Metric mismatch '+name)
            if m['missed_failures']!=b:raise ValueError('Missed failures mismatch')
            matrices+=1
    report=ROOT/'reports/MATH4050_Final_Report_Gechleng_Lim.pdf';raw=report.read_bytes()
    if sha(report)!=REPORT_SHA:raise ValueError('Approved polished PDF changed')
    pages=len(re.findall(rb'/Type\s*/Page\b',raw))
    if pages!=17 or not raw.startswith(b'%PDF-') or b'%%EOF' not in raw[-1024:]:raise ValueError('PDF structure changed')
    checked=0
    if publication_manifest:
        manifest=json.loads((ROOT/'PUBLICATION_MANIFEST_SHA256.json').read_text())
        # Local instructions may exist on disk, but never in publication metadata/index.
        publication_files=(ROOT/'docs/PUBLICATION_FILES_Gechleng_Lim.txt').read_text().splitlines()
        if len(publication_files)!=len(set(publication_files)):
            raise ValueError('Duplicate publication paths')
        expected=set(manifest)|{'PUBLICATION_MANIFEST_SHA256.json'}
        if set(publication_files)!=expected:
            raise ValueError('Publication file list and manifest differ')
        if any(re.search(r'(^|/)agents?\.md$', path, re.I) for path in expected):
            raise ValueError('Internal agent configuration must not be published')
        if (ROOT/'.git').exists():
            import subprocess
            tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split('\0')
            if any(re.search(r'(^|/)agents?\.md$', path, re.I) for path in tracked if path):
                raise ValueError('Internal agent configuration is tracked/staged')
        for path,h in manifest.items():
            if sha(ROOT/path)!=h:raise ValueError('Publication hash mismatch '+path)
            checked+=1
    return {'dataset_rows':len(expanded),'student_cells':len(student['cells']),'student_outputs':outputs,'executable_ASTs_and_historical_outputs':'unchanged','frozen_configurations':len(frozen['unique_models']),'matrix_metric_checks':matrices,'freeze_sha256':freeze_hash,'report_pages':pages,'report_sha256':REPORT_SHA,'publication_hashes_checked':checked,'training_or_predictions_executed':False}

if __name__=='__main__':print(json.dumps(verify(publication_manifest=True),indent=2))
