"""Offline educational demonstration on an invented feature vector, not a diagnostic tool."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .data import FEATURES, CATEGORIES, DEFAULT_DATA, load_data, split_indices
from .models import classification_candidates

SYNTHETIC = dict(zip(FEATURES,[55,0,2,130,220,0,0,150,0,1.,2,0,3]))

def validate_sample(sample):
    if set(sample)!=set(FEATURES):
        raise ValueError("Expected exactly the 13 named features")
    for col,value in sample.items():
        if value is None:
            if col in ("ca","thal"): continue
            raise ValueError(f"Missing {col} is unsupported by this demo")
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
            raise ValueError(f"Expected finite numeric value for {col}")
        if col in CATEGORIES and value not in CATEGORIES[col]:
            raise ValueError(f"Invalid category for {col}")
    return pd.DataFrame([sample],columns=FEATURES)

def demo(report_path,data_path=DEFAULT_DATA):
    report=json.loads(Path(report_path).read_text())
    X,y,audit=load_data(data_path)
    if report["data"]["sha256"]!=audit["sha256"]:
        raise ValueError("Dataset hash differs from the experiment report")
    seed=report["seed"]
    spec=report["classification"]
    name=spec["selected_model"]
    model,_=classification_candidates(X.columns,seed)[name]
    model.set_params(**spec["models"][name]["best_params"])
    tr,_,_=split_indices(len(X),seed,y)
    if spec["selected_calibration"]=="sigmoid":
        model=CalibratedClassifierCV(clone(model),method="sigmoid",
              cv=StratifiedKFold(5,shuffle=True,random_state=seed),ensemble=False)
    elif spec["selected_calibration"]!="raw":
        raise ValueError("Unknown calibration type")
    with threadpool_limits(limits=1):
        model.fit(X.iloc[tr],y.iloc[tr])
        p=float(model.predict_proba(validate_sample(SYNTHETIC))[0,1])
    return {"notice":"Invented example for ML education only; not a clinical diagnosis or risk estimate.",
            "model":name,"model_output_class_1":p,"experimental_threshold":spec["threshold"],
            "experimental_class":int(p>=spec["threshold"])}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=Path("results/report.json"))
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    args=p.parse_args()
    print(json.dumps(demo(args.report,args.data),indent=2))
