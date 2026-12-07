"""Gechleng Lim: non-training final deliverable regression checks."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify_submission_Gechleng_Lim import verify

class SubmissionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.result=verify()
    def test_named_notebook_preserves_executable_evidence(self):
        self.assertEqual(self.result['student_cells'],130);self.assertEqual(self.result['student_outputs'],88)
        self.assertEqual(self.result['executable_ASTs_and_historical_outputs'],'unchanged')
    def test_all_frozen_matrices_and_metrics(self):
        self.assertEqual(self.result['frozen_configurations'],17);self.assertEqual(self.result['matrix_metric_checks'],34)
        self.assertFalse(self.result['training_or_predictions_executed'])
    def test_approved_report_structure(self):self.assertEqual(self.result['report_pages'],17)

if __name__=='__main__':unittest.main(verbosity=2)
