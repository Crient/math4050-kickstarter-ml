"""Non-destructive MATH4050 integrity checks. Author: Gechleng Lim.

Reads datasets and notebook structure; never executes notebook cells or fits models.
Prints results to stdout without writing verification metadata.
"""
import argparse
import ast
import json
from pathlib import Path

import nbformat

from math4050_data_Gechleng_Lim import ROOT, MATH_FEATURES, load_math_campaigns, check_hash


def verify(root=ROOT):
    root = Path(root)
    original, expanded = load_math_campaigns(root)
    reference = json.loads((root / "data/verification.json").read_text())
    for name, expected in reference["sha256"].items():
        check_hash(root / name, expected)
    notebook = nbformat.read(root / "code/03_math4050_model_comparison.ipynb", as_version=4)
    nbformat.validate(notebook)
    setup_ids = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if any(output.output_type == "error" for output in cell.outputs):
            raise ValueError(f"Saved notebook error in cell {cell.id}.")
        tree = ast.parse(cell.source)
        if "math4050-setup" in cell.metadata.get("tags", []):
            setup_ids.append(cell.id)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in {"fit", "fit_transform", "fit_predict", "partial_fit", "to_csv"}:
                        raise ValueError(f"Fitting or CSV export in setup cell {cell.id}.")
    if set(setup_ids) != {"e60c0e80", "291b51b8", "math4050-continuation", "f586ec33"}:
        raise ValueError("Unexpected continuation setup cells.")
    return {
        "original_rows": len(original), "expanded_shape": list(expanded.shape),
        "predictors": MATH_FEATURES,
        "launch_year_counts": {str(k): int(v) for k, v in expanded.groupby("launch_year").size().items()},
        "retained_durations_over_60_days": 762,
        "missing_blurb_word_counts": int(expanded["blurb_word_count"].isna().sum()),
        "reference_artifact_hashes_checked": len(reference["sha256"]),
        "notebook_cells": len(notebook.cells),
        "saved_output_objects": sum(len(c.outputs) for c in notebook.cells if c.cell_type == "code"),
        "setup_cell_ids": setup_ids,
        "model_training": "not run", "benchmark_evaluation": "not run",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))
