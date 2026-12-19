# Data provenance and dictionary

Only the 14-column **processed.cleveland.data** file from the supplied UCI Heart Disease archive is included. The archive warns that the unprocessed Cleveland file is corrupted. No other site or raw 76-column file is used. The source's SHA-256 is recorded in every experiment report.

Attribution: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Cleveland principal investigator: Robert Detrano. Data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original file is unmodified. Source: https://archive.ics.uci.edu/dataset/45/heart+disease

| Raw column | Description | Encoding |
| --- | --- | --- |
| age | Age in years | numeric |
| sex | Recorded sex | 0 female, 1 male |
| cp | Chest pain category | 1–4 |
| trestbps | Resting blood pressure, mm Hg | numeric |
| chol | Serum cholesterol, mg/dL | numeric; regression target only for that task |
| fbs | Fasting blood sugar > 120 mg/dL | 0/1 |
| restecg | Resting ECG category | 0–2 |
| thalach | Maximum heart rate achieved | numeric |
| exang | Exercise-induced angina | 0/1 |
| oldpeak | Exercise-induced ST depression relative to rest | numeric |
| slope | Peak exercise ST segment slope | 1–3 |
| ca | Major vessels colored by fluoroscopy | 0–3, treated categorically |
| thal | Thal category | 3, 6, 7 |
| num | Original disease label | 0 or 1–4; binary target is num > 0 |

The recorded sex column and other attributes are historical database descriptors, not contemporary clinical definitions. Do not infer patient identity, causality or diagnose anyone from this educational project. Missing '?' values are parsed as NaN. No imputation of labels or cholesterol target. All learned preprocessing is trained only within the corresponding training subset.
