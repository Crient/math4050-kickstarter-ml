"""Gechleng Lim: validation ledger correctness and isolation checks, no new fits."""
from pathlib import Path
import sys,json,unittest,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from math4050_experiments_Gechleng_Lim import metrics,log_numeric,plan,context
from math4050_validation_review_Gechleng_Lim import read_records,recommendations
from math4050_data_Gechleng_Lim import load_math_campaigns

class ValidationChecks(unittest.TestCase):
    def test_failure_metrics_and_axes(self):
        r=metrics([0,0,1,1],[0,1,0,1])
        self.assertEqual(r['confusion_matrix'],[[1,1],[1,1]])
        self.assertEqual(r['missed_failures'],1)
        for key in ['accuracy','classification_error_rate','failure_precision','failure_recall','failure_f1']:self.assertEqual(r[key],.5)

    def test_log_sensitivity_changes_only_goal_and_age(self):
        x=np.array([[9.,2.,3.,4.,99.]])
        result=log_numeric(x)
        np.testing.assert_allclose(result[:,[0,4]],np.log1p(x[:,[0,4]]))
        np.testing.assert_equal(result[:,[1,2,3]],x[:,[1,2,3]])
        np.testing.assert_equal(x,[[9.,2.,3.,4.,99.]])

    def test_all_records_and_exact_metric_arithmetic(self):
        records=read_records();self.assertEqual(len(records),len(plan()))
        self.assertEqual(len(records),60)
        for r in records:
            with self.subTest(id=r['spec']['id']):
                self.assertEqual(r['status'],'complete')
                self.assertEqual(r['context'],context())
                self.assertEqual(r['training_years'],[2024]);self.assertEqual(r['validation_years'],[2025])
                self.assertIsNone(r['sampling']);self.assertEqual(r['encoded_columns'],224)
                self.assertGreaterEqual(r['fit_seconds'],0)
                for split,counts in [('training',[6847,13734]),('validation',[7591,18115])]:
                    m=r[split];cm=np.array(m['confusion_matrix']);np.testing.assert_equal(cm.sum(axis=1),counts)
                    a,b,c,d=cm.ravel();n=cm.sum()
                    self.assertAlmostEqual(m['accuracy'],(a+d)/n)
                    self.assertAlmostEqual(m['classification_error_rate'],(b+c)/n)
                    self.assertAlmostEqual(m['failure_recall'],a/(a+b))
                    self.assertAlmostEqual(m['failure_precision'],a/(a+c) if a+c else 0)
                    self.assertAlmostEqual(m['failure_f1'],2*a/(2*a+b+c) if 2*a+b+c else 0)
                    self.assertEqual(m['missed_failures'],b)
                if r['spec']['family']=='PCA_Logistic' and r['spec'].get('components') is not None:
                    self.assertTrue(r['pca_centered']);self.assertEqual(len(r['explained_variance_ratio']),r['spec']['components'])
                    np.testing.assert_allclose(np.cumsum(r['explained_variance_ratio']),r['cumulative_explained_variance'])
                    self.assertLessEqual(r['cumulative_explained_variance'][-1],1.000001)
                if r['spec']['family']=='MLP':
                    self.assertEqual(len(r['loss_curve_']),r['n_iter_']);self.assertFalse(r['spec']['params']['early_stopping'])

    def test_primary_recommendations_exclude_sensitivity(self):
        records=read_records();by_id={r['spec']['id']:r for r in records}
        for candidate in recommendations(records):
            selected=by_id[candidate['id']];self.assertEqual(selected['spec']['representation'],'primary')
            family=candidate['classifier']
            group=[r for r in records if r['spec']['representation']=='primary' and (r['spec']['family'] in ['LinearSVC','RBF_SVC'] if family=='SVM' else r['spec']['family']==family)]
            if family=='PCA_Logistic':group=[r for r in group if r['spec'].get('components') is not None]
            self.assertEqual(selected['validation']['failure_f1'],max(r['validation']['failure_f1'] for r in group))

    def test_datasets_and_historical_evidence(self):
        load_math_campaigns(ROOT)
        backup=ROOT/'.cache/notebook_backups/training-20261205T041255Z/files/code/03_math4050_model_comparison.ipynb'
        if not backup.exists():self.skipTest('Local checkpoint absent in another checkout; archived recovery supplied separately')
        before=json.loads(backup.read_text());after=json.loads((ROOT/'code/03_math4050_model_comparison.ipynb').read_text());lookup={c['id']:c for c in after['cells']}
        self.assertEqual(len(after['cells']),130)
        for c in before['cells']:
            if c['cell_type']=='code' and ''.join(c['source']).strip():
                d=lookup[c['id']];self.assertEqual(c['source'],d['source']);self.assertEqual(c['outputs'],d['outputs']);self.assertEqual(c['execution_count'],d['execution_count'])
            if c['cell_type']=='markdown' and ('My interpretation' in ''.join(c['source']) or 'My data interpretation' in ''.join(c['source']) or 'My preprocessing interpretation' in ''.join(c['source'])):
                self.assertEqual(c,lookup[c['id']])

if __name__=='__main__':unittest.main(verbosity=2)
