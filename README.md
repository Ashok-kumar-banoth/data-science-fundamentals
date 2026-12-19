# Data Science Fundamentals — Classical ML Experiment Lab

A reproducible reconstruction and extension of a July 2025 IIT Bombay coursework case study: heart disease classification, cholesterol regression, PCA and K-Means. The assignment and placement notes were available, but the original notebook was not. This is **educational ML**, not medical advice, diagnosis, screening or a clinical risk tool.

## Run offline

Python 3.11 or 3.12 recommended. The verified environment and exact data fingerprint are in [results/report.json](results/report.json). No GPU or API keys.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ml_lab.experiment --out results
.\.venv\Scripts\python.exe -m ml_lab.demo
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m ml_lab.experiment --out results
.venv/bin/python -m ml_lab.demo
```

The demo re-fits the selected pipeline using the report's seed, hyperparameters and training split; it verifies the input dataset hash and uses an invented feature vector only. Do not use it for real patients.

## Key measured results (single fixed holdout)

| Task | Result |
| --- | --- |
| Classification: CV-selected logistic + feature selection | Test ROC-AUC 0.956, AP 0.952, F1 0.881 (61 records) |
| Supplementary training-only nested CV | Mean outer ROC-AUC 0.879, SD 0.022 |
| Regression: CV-selected Ridge | Test MAE 41.93 mg/dL, RMSE 60.33 mg/dL, R² 0.101 |
| PCA and K-Means | 28 encoded features → 14 PCs, 95.38% variance; held-out silhouette 0.173, bootstrap mean ARI 0.832 |

23 automated tests passed on Linux/Python 3.12. These are historical-dataset educational results, not diagnostic performance in deployment. See the [full report](docs/RESULTS.md) for baselines, negative findings and limitations.

Run the supplementary nested model-selection audit separately: `python -m ml_lab.nested_cv`. The optional reconstructed [coursework notebook](coursework_lab.ipynb) uses the same library; open it in Jupyter with the repository environment as kernel (install Jupyter separately if needed).

## Experimental protocol

- **Classification:** fixed stratified 60/20/20 (181/61/61) train/validation/test, seed 42. Five-fold stratified training-only CV selects by mean ROC-AUC. Dummy prior, logistic (scaled, unscaled, PCA95, feature selection), random forest and gradient boosting share splits. Median numeric / mode categorical imputation, one-hot encoding and scaling (where needed) fitted inside each fold. Candidate count is reported; search budgets differ by model and CV winner scores are selection-optimistic.
- **Supplementary nested CV:** only the original 181 training records; five outer folds with three inner folds repeat the family and parameter selection procedure. This audit was added after the primary protocol was frozen and does not alter its choices or touch its holdout.
- **Calibration:** winner only, sigmoid from out-of-fold training predictions; compare calibrated vs raw on separate validation log loss. Threshold optimizes validation F1 over 0.05–0.95 in steps of 0.05 (ties nearest 0.5, then lower). Lock all choices before test inference. Threshold is educational, not a clinical operating point.
- **Regression:** separate random 60/20/20 split, cholesterol in original mg/dL units; 12 remaining features, no disease target. Dummy mean, OLS, ridge selected by training CV MAE. Pearson correlations of continuous features calculated on training only.
- **Clustering:** separate label-free random 60/20/20 split. Compare standardized numeric plus one-hot representation and 95%-variance PCA. K-Means k=2–8; select separately by validation silhouette; test silhouette on holdout. Bootstrap stability uses 12 training resamples, re-fitting preprocessing, PCA and K-Means, and mean pairwise ARI on the same validation records. This is conditional stability, not independent clinical phenotypes.
- **Error analysis:** confusion matrices, calibration plots, test stratified bootstrap AUC interval (fixed predictions, not training uncertainty), test permutation importance, missing ca/thal stress test, exploratory recorded-sex subgroup metrics with small sample counts. Never retune on these results.

## Architecture

```mermaid
flowchart TD
  A[Processed Cleveland dataset] --> B[Schema, missingness, duplicate audit]
  B --> C[Task-specific fixed split]
  C --> D[Train folds: fit preprocessing and candidate models]
  D --> E[Training CV selects model and parameters]
  E --> F[Validation selects calibration and threshold]
  F --> G[Locked test metrics and error analysis]
  E --> H[Regression benchmarks]
  C --> I[Train preprocessing and PCA; fit K-Means]
  I --> J[Validation silhouette and bootstrap stability]
  J --> K[Holdout silhouette]
  G --> L[Aggregate JSON and plots]
  H --> L
  K --> L
```

- `ml_lab/data.py`: schema and deterministic splits
- `ml_lab/models.py`: sklearn ColumnTransformer / Pipeline and candidate grids
- `ml_lab/metrics.py`: scoring, threshold policy, bootstrap interval
- `ml_lab/experiment.py`: orchestration, evaluation and reporting
- `ml_lab/demo.py`: offline synthetic example
- `tests/`: data, leakage, metrics, demo and integration checks
- [Data dictionary and license](data/README.md)
- [Results and interpretation](docs/RESULTS.md)
- [Interview preparation](docs/INTERVIEW.md)
- [Model card](docs/MODEL_CARD.md)

## Limits

The historical Cleveland data are small, single-site and not representative of a modern deployment population. The test partition is a newly designated holdout within familiar coursework data, not prospective or externally validated. Some input variables may be downstream diagnostic workup measurements. The modeling objective is retrospective association, not prediction before a clinical event. No causal, medical, fairness, deployment or generalization claims. Raw individual predictions are not exported; all reported results are aggregates.
