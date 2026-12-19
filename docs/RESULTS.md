# Verified experiment report

Seed 42; Python 3.12.16, scikit-learn 1.8.0; CPU only, one numerical thread. Data hash: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`. Split 181/61/61 for each task. Raw results: [JSON](../results/report.json).

## Classification

| Candidate | Training CV ROC-AUC mean ± SD | Test ROC-AUC | Test AP | Test F1 at 0.5 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| dummy | 0.5000 ± 0.0000 | 0.5000 | 0.4590 | 0.0000 | 0.2483 |
| logistic | 0.8861 ± 0.0458 | 0.9589 | 0.9532 | 0.9000 | 0.0936 |
| logistic_unscaled | 0.8811 ± 0.0428 | 0.9589 | 0.9534 | 0.8667 | 0.0878 |
| logistic_pca95 | 0.8848 ± 0.0462 | 0.9556 | 0.9494 | 0.9000 | 0.0952 |
| logistic_select50 | 0.8885 ± 0.0324 | 0.9556 | 0.9517 | 0.8814 | 0.0903 |
| random_forest | 0.8865 ± 0.0441 | 0.9416 | 0.9306 | 0.8667 | 0.1153 |
| gradient_boosting | 0.8725 ± 0.0433 | 0.9226 | 0.9179 | 0.8276 | 0.1328 |

Training CV selected logistic_select50 (C=1). Full logistic had slightly higher test AUC, but was not chosen retrospectively. The winner's CV advantage is small relative to between-fold variation.

Raw probabilities won validation log loss (0.2977 vs 0.3081 sigmoid). At validation-selected threshold 0.45: test AUC 0.9556, AP 0.9517, accuracy 0.8852, F1 0.8814; confusion matrix [[28, 5], [2, 26]] in actual-row / predicted-column order. Test AUC stratified fixed-prediction bootstrap interval: [0.9069, 0.9913]. Small test set, not an external validation or a model-selection-adjusted interval.

Stress test masking ca and thal on every test row reduced F1 from 0.881 to 0.634 and recall from 0.929 to 0.464. This shows sensitivity to missing workup-related variables. Permutation importance had largest mean AUC drops for ca and cp; these are association-based diagnostic features, not causal factors. Recorded-sex subgroup sizes were 20 and 41; no fairness conclusion.

![Classification evaluation](../results/classification.png)

![Validation threshold](../results/threshold.png)

## Cholesterol regression

| Model | CV MAE | Test MAE (mg/dL) | Test RMSE (mg/dL) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| mean | 40.21 | 45.39 | 63.71 | -0.003 |
| linear | 42.37 | 41.93 | 62.03 | 0.049 |
| ridge | 38.91 | 41.93 | 60.33 | 0.101 |

Ridge (alpha=100) won training CV MAE and achieved lower test RMSE than the mean baseline, but R² ≈ 0.10 indicates weak explanatory power. OLS and Ridge have nearly identical test MAE. No claim of clinically meaningful accuracy.

![Training-only correlations](../results/regression_correlation.png)

## K-Means clustering

Training PCA reduced 28 encoded columns to 14 components, retaining 95.38% variance. Both representations selected k=2 from validation silhouette.

| Representation | Test silhouette | Bootstrap mean pairwise ARI (validation) |
| --- | ---: | ---: |
| encoded | 0.164 | 0.834 |
| pca95 | 0.173 | 0.832 |

PCA slightly improved held-out silhouette, but both scores are low: the two groups are weakly separated despite stable assignments. They are not validated patient subtypes. Geometry depends on scaling and categorical encoding.

![PCA and clustering](../results/clustering.png)

## Supplementary nested cross-validation

After freezing the primary experiment, a 5-outer/3-inner nested CV audit was run using only its original 181 training records. Every outer fold selects a model family and hyperparameters using inner-fold AUC, then evaluates the winner on its untouched outer assessment fold. Mean outer ROC-AUC **0.8791 ± 0.0222** (SD); winners varied: scaled logistic twice, PCA logistic once, feature-selected logistic once and random forest once. This confirms that the small training-CV differences do not establish a uniquely superior model. This audit does not modify the primary holdout evaluation. [Raw nested CV report](../results/nested_cv.json).

## Verification
23 tests passed (13.47 s, Linux/Python 3.12) with external pytest plugin auto-loading disabled and joblib core count set to one. End-to-end test reruns the primary protocol and demo. Nested audit executed separately. CI configuration covers Linux/Windows Python 3.11/3.12; actual hosted CI and local Windows reproduction remain unverified.
