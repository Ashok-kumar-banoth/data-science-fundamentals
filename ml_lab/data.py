"""Read the original processed Cleveland data, validate before splitting."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
TARGET = "num"
CATEGORIES = {"sex": [0,1], "cp": [1,2,3,4], "fbs": [0,1],
              "restecg": [0,1,2], "exang": [0,1], "slope": [1,2,3],
              "ca": [0,1,2,3], "thal": [3,6,7]}
NUMERIC = [c for c in FEATURES if c not in CATEGORIES]
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "processed.cleveland.data"

def load_data(path=DEFAULT_DATA):
    path = Path(path)
    df = pd.read_csv(path, header=None, na_values="?")
    if df.shape[1] != 14 or df.empty:
        raise ValueError("Expected 14 columns and at least one record")
    df.columns = FEATURES + [TARGET]
    df = df.apply(pd.to_numeric, errors="raise")
    if np.isinf(df.to_numpy()).any():
        raise ValueError("Infinite values")
    if not df[TARGET].isin(range(5)).all():
        raise ValueError("Expected complete integer labels 0–4")
    for col, allowed in CATEGORIES.items():
        if not df[col].dropna().isin(allowed).all():
            raise ValueError(f"Invalid category in {col}")
    if df[FEATURES].duplicated().any():
        raise ValueError("Duplicate feature rows: investigate and group/deduplicate before splitting")
    if df["chol"].isna().any():
        raise ValueError("Missing regression target")
    return df[FEATURES], (df[TARGET] > 0).astype(int), {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(df), "features": len(FEATURES),
        "missing": {k:int(v) for k,v in df.isna().sum().items()},
        "labels": {str(k):int(v) for k,v in (df[TARGET]>0).value_counts().sort_index().items()},
        "duplicate_feature_rows": 0,
    }

def split_indices(n, seed=42, stratify=None):
    """60/20/20 approx; no learned transforms before split."""
    idx = np.arange(n)
    trainval, test = train_test_split(idx, test_size=.2, random_state=seed, stratify=stratify)
    labels = None if stratify is None else np.asarray(stratify)[trainval]
    train, val = train_test_split(trainval, test_size=.25, random_state=seed, stratify=labels)
    return train, val, test
