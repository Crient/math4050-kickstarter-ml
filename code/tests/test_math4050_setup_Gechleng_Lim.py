"""Continuation safety and data contract tests. Author: Gechleng Lim."""
from contextlib import ExitStack, redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import nbformat
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from math4050_data_Gechleng_Lim import (
    ORIGINAL_SHA256, MATH_FEATURES, check_hash, load_math_campaigns, validate_math_campaigns,
)
from verify_math4050_Gechleng_Lim import verify


class ContinuationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original, cls.expanded = load_math_campaigns(ROOT)

    def test_frozen_csv_contract_and_original_columns(self):
        self.assertEqual(self.expanded.shape, (63075, 15))
        pd.testing.assert_frame_equal(self.original, self.expanded[self.original.columns])
        self.assertEqual(len(MATH_FEATURES), 10)

    def test_altered_bytes_fail_without_repair(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "changed.csv"
            path.write_bytes(b"changed dataset\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                check_hash(path, ORIGINAL_SHA256)
            self.assertEqual(path.read_bytes(), b"changed dataset\n")

    def test_duplicate_id_is_rejected(self):
        altered = self.expanded.copy()
        altered.loc[1, "id"] = altered.loc[0, "id"]
        with self.assertRaisesRegex(ValueError, "unique campaign IDs"):
            validate_math_campaigns(self.original, altered)

    def test_changed_original_predictor_is_rejected(self):
        altered = self.expanded.copy()
        altered.loc[0, "funding_goal_usd"] += 1
        with self.assertRaisesRegex(ValueError, "Original columns"):
            validate_math_campaigns(self.original, altered)

    def test_invalid_added_features_are_rejected(self):
        for column, value, message in [
            ("project_age_at_launch_days", -1, "Invalid values"),
            ("launch_weekday", 9, "weekdays"),
            ("blurb_word_count", 1.5, "integer counts"),
            ("title_word_count", None, "missing values"),
        ]:
            with self.subTest(column=column):
                altered = self.expanded.copy()
                altered.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_math_campaigns(self.original, altered)

    def test_setup_from_root_and_code_without_fits_archives_or_exports(self):
        path = ROOT / "code/03_math4050_model_comparison.ipynb"
        before = path.read_bytes()
        notebook = nbformat.read(path, as_version=4)
        cells = [c for c in notebook.cells if "math4050-setup" in c.metadata.get("tags", [])]
        self.assertEqual(len(cells), 4)
        forbidden = [Pipeline, ColumnTransformer, SimpleImputer, StandardScaler,
                     OneHotEncoder, DummyClassifier, LogisticRegression,
                     DecisionTreeClassifier, RandomForestClassifier, KNeighborsClassifier]
        previous_cwd = Path.cwd()
        try:
            for cwd in [ROOT, ROOT / "code"]:
                with self.subTest(cwd=cwd), ExitStack() as stack:
                    for estimator in forbidden:
                        for method in ["fit", "fit_transform", "fit_predict", "partial_fit"]:
                            if hasattr(estimator, method):
                                stack.enter_context(patch.object(estimator, method, side_effect=AssertionError("Setup attempted fitting")))
                    stack.enter_context(patch.object(ZipFile, "__init__", side_effect=AssertionError("Setup opened archive")))
                    stack.enter_context(patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("Setup exported CSV")))
                    os.chdir(cwd)
                    namespace = {}
                    with redirect_stdout(io.StringIO()):
                        for cell in cells:
                            exec(compile(cell.source, f"setup:{cell.id}", "exec"), namespace)
                    self.assertEqual(namespace["X_train"].shape, (20581, 10))
                    self.assertEqual(namespace["X_val"].shape, (25706, 10))
                    self.assertEqual(list(namespace["X_train"].columns), MATH_FEATURES)
                    self.assertEqual(int(namespace["X_val"]["blurb_word_count"].isna().sum()), 1)
                    self.assertNotIn("baseline_val", namespace)
                    self.assertNotIn("X_test", namespace)
                    self.assertNotIn("logistic_model", namespace)
                    with self.assertRaises(NotFittedError):
                        check_is_fitted(namespace["preprocess"])
        finally:
            os.chdir(previous_cwd)
        self.assertEqual(path.read_bytes(), before)

    def test_read_only_verifier(self):
        result = verify(ROOT)
        self.assertGreaterEqual(result["saved_output_objects"], 47)  # New validation review cells add outputs; history is checked separately.
        self.assertEqual(result["model_training"], "not run")


if __name__ == "__main__":
    unittest.main(verbosity=2)
