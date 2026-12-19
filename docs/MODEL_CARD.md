# Educational experiment model card

**Intended use:** demonstrate classical ML concepts on the historical processed UCI Cleveland data. No use for clinical decision-making, diagnosis, screening, treatment, patient-specific risk estimation, or deployment.

**Model selection:** training-only stratified CV over fixed candidates; separate validation for raw vs sigmoid calibration and F1 threshold; fixed test metrics. Exact seed, chosen model, params, probability variant, threshold and metrics in results/report.json. No claim of optimization against clinical requirements.

**Data:** 303 records with 13 raw features; binary label from original 0–4 diagnosis variable. Missing fields imputed inside pipelines. Original data source and license in data/README.md. The original coursework notebook is unavailable; this is a reconstruction with new experiments.

**Evaluation:** report includes ranking, threshold, calibration, fixed-prediction bootstrap, subgroup counts and test missing-field stress. Subgroups are descriptive only; sample sizes are insufficient for fairness conclusions. Variables may reflect diagnostic procedures, so the model does not estimate future disease in an asymptomatic population.

**Demo:** synthetic input only, offline retraining from the report and dataset hash; no API and no patient data entry. Outputs experimental label probability and threshold class, not a calibrated clinical risk estimate.

**Limitations:** historical, small, single-source data; no external, temporal or prospective validation; possible spectrum and selection bias. Training CV tuning uncertainty and population drift are not captured by the test bootstrap. No guarantee of calibration or stability outside this dataset.
