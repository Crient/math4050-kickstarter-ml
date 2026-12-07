"""Read-only MATH4050 dataset validation. Author: Gechleng Lim."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from kickstarter import FEATURES, load_cleaned

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SHA256 = "b6c852abfce2d0dced78816e348edc59b3b919485f0401e123d7764a77fb3e2e"
MATH_SHA256 = "fc088e33ef63eee76a240b8b26d2545941e06942729e93dad31a889149565f4e"
NEW_FEATURES = [
    "subcategory", "title_word_count", "blurb_word_count",
    "project_age_at_launch_days", "launch_weekday",
]
MATH_FEATURES = list(FEATURES) + NEW_FEATURES
YEAR_COUNTS = {2024: 20581, 2025: 25706, 2026: 16788}


def check_hash(path, expected):
    """Fail before loading altered bytes; never repair or overwrite a dataset."""
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Dataset SHA-256 mismatch: {path}; expected {expected}, got {actual}")
    return actual


def validate_math_campaigns(original, expanded):
    """Validate the frozen export, including alignment with every original column."""
    if list(expanded.columns) != list(original.columns) + NEW_FEATURES:
        raise ValueError("Unexpected expanded dataset columns or column order.")
    if len(expanded) != 63075 or not expanded["id"].is_unique:
        raise ValueError("Expected 63,075 unique campaign IDs.")
    if expanded.groupby("launch_year").size().to_dict() != YEAR_COUNTS:
        raise ValueError("Unexpected launch-year counts.")
    try:
        pd.testing.assert_frame_equal(original, expanded[original.columns])
    except AssertionError as exc:
        raise ValueError("Original columns or campaign order changed.") from exc
    expected_missing = {column: 0 for column in expanded.columns}
    expected_missing["blurb_word_count"] = 1
    if expanded.isna().sum().to_dict() != expected_missing:
        raise ValueError("Unexpected missing values in the expanded dataset.")
    missing_ids = expanded.loc[expanded["blurb_word_count"].isna(), "id"].tolist()
    if missing_ids != ["1251827151"]:
        raise ValueError("Unexpected campaign with missing blurb word count.")
    if not expanded["subcategory"].astype(str).str.strip().ne("").all():
        raise ValueError("Subcategory cannot be blank.")
    for column in ["title_word_count", "blurb_word_count", "project_age_at_launch_days"]:
        values = expanded[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid values in {column}.")
        if column.endswith("word_count") and ((values < 1).any() or (values % 1 != 0).any()):
            raise ValueError(f"{column} must contain positive integer counts.")
    weekdays = pd.to_datetime(expanded["launch_utc"], utc=True).dt.dayofweek
    if not expanded["launch_weekday"].isin(range(7)).all() or not weekdays.eq(expanded["launch_weekday"]).all():
        raise ValueError("Launch weekdays disagree with UTC launch dates.")
    if int(expanded["duration_days"].gt(60).sum()) != 762:
        raise ValueError("Expected 762 retained source-derived durations over 60 days.")
    return expanded


def load_math_campaigns(root=ROOT):
    """Return both validated CSVs without archive access, preprocessing fits or writes."""
    root = Path(root)
    original_path = root / "data/kickstarter_cleaned_2024_2026.csv"
    expanded_path = root / "data/math4050_campaign_features.csv"
    check_hash(original_path, ORIGINAL_SHA256)
    check_hash(expanded_path, MATH_SHA256)
    original = load_cleaned(original_path)
    expanded = pd.read_csv(expanded_path, dtype={"id": "string"})
    validate_math_campaigns(original, expanded)
    return original, expanded
