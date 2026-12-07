"""Gechleng Lim: frozen-design, final metrics and preserved-evidence verification."""
from pathlib import Path
import sys,json,hashlib,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from math4050_final_Gechleng_Lim import verify_freeze,BASE,BENCH,DURATION,load

class FinalChecks(unittest.TestCase):
    def test_freeze_precedes_all_benchmark_workers(self):
        frozen,h=verify_freeze();events=[json.loads(line) for line in (BASE/'events_Gechleng_Lim.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['event'],'freeze_saved');self.assertEqual(events[0]['sha256'],h)
        workers=[e for e in events if e['event']=='benchmark_worker_authorized']
        self.assertEqual(len(workers),17)
        for e in workers:self.assertEqual(e['freeze_sha256'],h);self.assertGreaterEqual(e['utc'],frozen['created_utc'])
        self.assertEqual(len(frozen['groups']['primary']),8);self.assertEqual(len(frozen['unique_models']),17)

    def test_mlp_selection_reuses_200_and_uses_validation(self):
        records=[load(DURATION/(str(k)+'.json')) for k in [50,100,200,400]]
        self.assertEqual(load(DURATION/'200.json')['source_record_sha256'],hashlib.sha256((ROOT/'data/math4050/validation_Gechleng_Lim/MLP_09.json').read_bytes()).hexdigest())
        best=sorted(records,key=lambda r:(-r['validation']['failure_f1'],-r['validation']['accuracy'],r['spec']['params']['max_iter']))[0]
        self.assertEqual(best['spec']['params']['max_iter'],50)
        self.assertEqual(load(DURATION/'selection_Gechleng_Lim.json')['selected_budget'],50)

    def test_all_frozen_results_and_matrix_arithmetic(self):
        frozen,h=verify_freeze()
        for model in frozen['unique_models']:
            with self.subTest(id=model['spec']['id']):
                r=load(BENCH/(model['spec']['id']+'.json'));self.assertEqual(r['freeze_sha256'],h);self.assertEqual(r['spec'],model['spec']);self.assertEqual(r['exact_estimator_parameters'],model['exact_estimator_parameters'])
                self.assertEqual(r['training_years'],[2024,2025]);self.assertEqual(r['evaluation_year'],2026);self.assertEqual(r['preprocessing_fit_rows'],46287)
                for split,counts in [('training',[14438,31849]),('benchmark',[3979,12809])]:
                    m=r[split];cm=np.array(m['confusion_matrix']);np.testing.assert_equal(cm.sum(axis=1),counts)
                    a,b,c,d=cm.ravel();self.assertAlmostEqual(m['accuracy'],(a+d)/cm.sum());self.assertAlmostEqual(m['classification_error_rate'],(b+c)/cm.sum());self.assertEqual(m['missed_failures'],b)
                    self.assertAlmostEqual(m['failure_precision'],a/(a+c) if a+c else 0);self.assertAlmostEqual(m['failure_recall'],a/(a+b));self.assertAlmostEqual(m['failure_f1'],2*a/(2*a+b+c) if 2*a+b+c else 0)
                if model['spec'].get('components')==100:
                    self.assertTrue(r['pca_centered']);self.assertEqual(len(r['pca_mean']),r['encoded_columns']);np.testing.assert_allclose(np.cumsum(r['explained_variance_ratio']),r['cumulative_explained_variance'])

    def test_phase_checkpoint_preserves_all_prior_nonempty_code_outputs(self):
        checkpoint=ROOT/'.cache/notebook_backups/final-phase-20261205T043636Z/files/code/03_math4050_model_comparison.ipynb'
        if not checkpoint.exists():checkpoint=ROOT/'archive/Gechleng_Lim_before_final_comparison.ipynb'
        if not checkpoint.exists():self.skipTest('Historical checkpoint not present in this checkout')
        before=load(checkpoint)
        after=load(ROOT/'code/03_math4050_model_comparison.ipynb');lookup={c['id']:c for c in after['cells']}
        self.assertEqual(len(after['cells']),130)
        for c in before['cells']:
            if c['cell_type']=='code' and ''.join(c['source']).strip():self.assertEqual(c,lookup[c['id']])
            if c['cell_type']=='markdown' and 'My interpretation' in ''.join(c['source']):self.assertEqual(c,lookup[c['id']])

if __name__=='__main__':unittest.main(verbosity=2)
