# MATH4050 Kickstarter campaign success — Gechleng Lim

Final computational and written deliverables are published in this repository.
GitHub publication was explicitly approved after independent verification; Brightspace submission remains pending.

- **[Final report and scientific code appendix (PDF)](reports/MATH4050_Final_Report_Gechleng_Lim.pdf)** — 17 A4 pages: seven analysis pages and ten pages of actual scientific implementation listings.
- **[Commented student notebook](code/MATH4050_Kickstarter_Gechleng_Lim.ipynb)** — 130 cells, 88 saved outputs, completed interpretations and author comment.
- [Preserved computational notebook](code/03_math4050_model_comparison.ipynb) — unchanged historical evidence. Its earlier progress prompts are retained intentionally; the named notebook is the submission version.
- [Final integration audit](docs/FINAL_SUBMISSION_AUDIT_Gechleng_Lim.json), [exact reviewed publication files](docs/PUBLICATION_FILES_Gechleng_Lim.txt), and [approved commit plan](docs/PROPOSED_COMMIT_Gechleng_Lim.txt).

The report and named notebook depend on the supporting project files for reproducibility.
Keep the notebook inside `code/` with the accompanying `data/` and `visualizations/` directories.
View saved notebook outputs without executing cells. **Do not Run All:** retained historical
cells read external raw archives, export datasets or train models.

## Data and provenance

Independent MATH4050 extension of [DATA3125 commit 21a6242](https://github.com/Crient/data3125-kickstarter-analysis/tree/21a6242b3ec3a5c78f3d9d3de5af00189edc7c1a).
The original DATA3125 repository/submission is separate and unchanged. Its preparation/analysis
notebooks, five-input helper, results and six figures remain labeled reference evidence.
[Preserved DATA3125 methodology](docs/DATA3125_README.md) describes that historical work.

The cohort contains **63,075 unique campaigns**: 20,581 launched in 2024, 25,706 in 2025,
and 16,788 in 2026; 44,658 successes and 18,417 failures. Source: ten
[Web Robots snapshots](https://webrobots.io/kickstarter-datasets/) from January–October 2026.
Exact archive metadata is in [sources.json](sources.json); the raw ZIPs are not required to
load the saved CSVs and are excluded from Git.

| Dataset | SHA-256 |
| --- | --- |
| Original five-predictor CSV | `b6c852abfce2d0dced78816e348edc59b3b919485f0401e123d7764a77fb3e2e` |
| Expanded MATH4050 CSV | `fc088e33ef63eee76a240b8b26d2545941e06942729e93dad31a889149565f4e` |

Ten inputs are USD funding goal, duration, launch month, main category, country, subcategory,
title word count, blurb word count, project age at launch and launch weekday. One-hot columns
and duplicate transforms do not count as additional independent inputs. IDs/timestamps are
for joining, audit and justified feature derivation; launch year is for splitting; success is
the target (failure=0, success=1). Backers, final pledges and outcome fields are excluded.

Record selection keeps the first observation in sorted CSV-part order within campaign/snapshot,
then the latest snapshot per campaign. Conflicting records remain a limitation. Eligibility uses
deadlines before **2026-10-02 00:00 UTC**, with outcome timestamps at/after launch and before
that cutoff. The 762 source-derived durations above 60 days remain unchanged. The one missing
blurb count is handled by training-fitted median imputation. Snapshot predictor availability at
launch is unverified; this is a launch-year split, not a January 1 knowledge simulation.

## Evaluation and frozen evidence

Train on 2024; tune/select on 2025 using failure F1, then accuracy, then meaningful simplicity
for exact ties. The rule was established after reviewing the first four classifiers. All
learned preprocessing is training-fitted inside pipelines: median imputation and StandardScaler
for five numeric inputs, one-hot encoding with unknown categories ignored for five categorical
inputs. The 2024 representation has 224 encoded columns. Unknown fields produce all-zero
blocks; main category and subcategory are related.

There are 60 bounded validation configurations, a separate historical-repeatability check,
and a 50/100/200/400-epoch MLP follow-up reusing the 200-epoch record. Validation selected
MLP (32,), alpha=0.0001, maximum 50 epochs. Convergence warnings remain. No cross-validation
or early stopping was used. Repeated validation-grid maxima are not unbiased generalization estimates.

[Freeze manifest](data/math4050/final_Gechleng_Lim/configuration_freeze_Gechleng_Lim.json)
and its [hash](data/math4050/final_Gechleng_Lim/configuration_freeze_Gechleng_Lim.sha256)
were saved before any new 2026 predictions. Frozen SHA-256:
`46ab62b1b6f8a650cffa1757a40fe647a858c65d8adfb0e41cbebc10474bac1d`.
Seventeen unique frozen models were refitted on 2024–2025 (46,287 campaigns); shared
computations are reused across the primary, Null, sensitivity and matched PCA tables.
PCA is centered full-SVD PCA, refitted exclusively on combined training data; its dimension,
mean and explained variance were recomputed.

**2026 is a reused evaluation benchmark**, already inspected in DATA3125, not fresh untouched
or prospective deployment evidence. No model configuration was changed after examining these results.

| Frozen primary classifier | Accuracy | Classification error | Failure F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 83.61% | 16.39% | 60.35% |
| Decision Tree | 82.79% | 17.21% | 57.22% |
| Random Forest | 85.51% | 14.49% | 65.27% |
| KNN | 80.07% | 19.93% | 51.66% |
| LinearSVC | 83.39% | 16.61% | 59.39% |
| MLP | 84.15% | 15.85% | 62.92% |
| Gradient Boosting | 84.66% | 15.34% | 62.10% |
| XGBoost | 84.70% | 15.30% | 62.26% |
| Null Model | 76.30% | 23.70% | 0.00% |

Random Forest is the validation-selected primary leader, but misses 1,693 of 3,979 benchmark
failures. All metrics, including failure precision/recall and actual-row/predicted-column
confusion matrices in [0,1] order, are in the [final results directory](data/math4050/final_Gechleng_Lim).
Null failure precision is undefined; `zero_division=0` records zero. Four log1p goal/age
sensitivities remain separate. PCA100 is compared with the same C=1 Logistic Regression control:
benchmark failure F1 is 58.40% versus 60.08% without PCA. PCA variance retention is not a
classification objective. Results support no causal, profitability, demand or deployment claims.

## Professor requirements and progress

The final audit directly checked the original `math4050-CourseProject-Fa26.pdf`
from Downloads (retained locally; not republished). Due December 15, 2026; worth 20%.
The instructions specify no page limit or particular font.

| Requirement | Evidence |
| --- | --- |
| At least five listed techniques | Seven covered: Logistic Regression, Decision Trees, Random Forests, KNN, SVM, Neural Network and PCA. Gradient Boosting/XGBoost are additional scope. |
| Flexibility, overfitting/underfitting and bias–variance discussion | Bounded grids, MLP duration, complexity plots and completed report/notebook discussion; no formal decomposition claimed. |
| Dataset source and response | Report references [1]–[2]; success/failure defined; source manifest supplied. |
| Null Model, classification errors and matrices for every classifier | Report Tables V–VII and all exact training/validation/benchmark records. |
| Written report and scientific appendix | Final PDF, seven analysis plus ten actual-code appendix pages; supporting executable sources retained. |
| Commented Python notebook and student name | Named notebook with author comment and completed interpretation sections; report/notebook filenames include Gechleng Lim. |
| K-fold cross-validation | Example, not mandatory in supplied instructions; not performed and disclosed. |
| Publication/submission | GitHub publication approved and completed; Brightspace upload fields and submission remain pending. |

## Setup and read-only verification

Use Python 3.13 and a project-local virtual environment. The recorded environment used
Python 3.13.0, scikit-learn 1.9.1 and XGBoost 3.4.1. Direct dependencies are pinned in
[requirements.txt](requirements.txt); the [full recorded environment](data/math4050/validation_Gechleng_Lim/environment_freeze_Gechleng_Lim.txt)
is supplied. Do not install globally.

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python code/verify_math4050_Gechleng_Lim.py
./.venv/bin/python code/verify_submission_Gechleng_Lim.py
./.venv/bin/python -m unittest discover -s code/tests -p 'test_math4050*.py' -v
```

The verification commands read existing evidence; they do not fit models or generate new
predictions. The separate inherited `test_project.py` fits a reference tree, and inherited
`verify_project.py` writes reference metadata; neither is part of this no-training final audit.

For a fresh notebook kernel, run only visible cells **4, 6, 8, 27** (indices 3, 5, 7, 26)
to restore CSV inputs and unfitted preprocessing, without raw extraction. Saved outputs remain
available without running anything. Fitted historical models/candidate dictionaries are not
restored by setup. XGBoost import on macOS may need the local OpenMP environment supplied
by `math4050_local_runtime_Gechleng_Lim.local_environment()`; the explicit review runners set it.
No global OpenMP installation or binary patch was made.

## Reproduction instructions — reference only

Do not execute training commands merely to inspect the completed submission.
The sources are retained so an independent reader can deliberately reproduce runs in a
separate copy. Keep this workspace's frozen evidence intact.

- Validation runner: `python code/math4050_local_runtime_Gechleng_Lim.py --run`.
- MLP follow-up before a freeze: `python code/math4050_final_Gechleng_Lim.py --duration`;
  it intentionally refuses further selection after a freeze exists.
- Freeze verification: `python code/math4050_final_Gechleng_Lim.py --freeze` verifies the
  existing immutable manifest instead of replacing it.
- Frozen refit: `python code/math4050_final_Gechleng_Lim.py --benchmark` verifies/resumes
  existing records. To refit independently, use a separate copy with only derived benchmark
  records absent. Do not change the manifest, specifications or source versions.
- Read-only review rendering: `math4050_validation_review_Gechleng_Lim.py`,
  `math4050_final_review_Gechleng_Lim.py` and their `run_math4050_*review_Gechleng_Lim.py`
  wrappers regenerate display artifacts. They are not needed to view saved submission results.

`data/` retains all reference, validation, MLP-duration, freeze, benchmark, warning and
repeatability records; `visualizations/` retains six DATA3125 reference figures and separate
MATH4050 figures. Frozen scientific sources remain byte-identical to the computation.
Recoverable local checkpoints, original incoming package/manifest, and generated review
packets are preserved under ignored `.cache/` or `reviews/`. They are excluded from the published Git content.

Brightspace's known required deliverables are the final PDF and named notebook. A supporting
project ZIP is prepared, but upload it only if the actual assignment fields permit it.
GitHub publication is complete. No Brightspace submission has been made.

The linked integration audit and commit plan record the pre-publication review state.
Their historical approval-pending wording does not change the published project status above.
