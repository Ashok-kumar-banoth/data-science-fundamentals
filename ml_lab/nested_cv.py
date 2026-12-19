"""Supplementary nested CV audit on the original classification training partition only.

Estimate the family/parameter selection procedure, not just the winning tuned estimator.
The audit is descriptive and does not alter the frozen experiment choices.
"""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .data import DEFAULT_DATA, load_data, split_indices
from .models import classification_candidates

def nested_audit(data=DEFAULT_DATA, seed=42):
    X,y,audit=load_data(data)
    train,_,_=split_indices(len(X),seed,y)
    X,y=X.iloc[train],y.iloc[train]
    outer=StratifiedKFold(5,shuffle=True,random_state=seed+1)
    folds=[]
    with threadpool_limits(limits=1):
        for j,(tr,va) in enumerate(outer.split(X,y)):
            inner=StratifiedKFold(3,shuffle=True,random_state=seed+100+j)
            scores={}
            for name,(model,grid) in classification_candidates(X.columns,seed).items():
                if name=="dummy": continue
                search=GridSearchCV(model,grid,scoring="roc_auc",cv=inner,n_jobs=1,error_score="raise")
                search.fit(X.iloc[tr],y.iloc[tr])
                scores[name]=search
            name=max(scores,key=lambda n:scores[n].best_score_)
            winner=scores[name]
            p=winner.predict_proba(X.iloc[va])[:,1]
            folds.append({"fold":j+1,"train_n":len(tr),"assessment_n":len(va),
                "winner":name,"parameters":winner.best_params_,"inner_auc":float(winner.best_score_),
                "outer_auc":float(roc_auc_score(y.iloc[va],p))})
    values=[f["outer_auc"] for f in folds]
    return {"dataset_sha256":audit["sha256"],"seed":seed,"n":len(X),"outer_folds":5,
            "inner_folds":3,"folds":folds,"winner_counts":dict(Counter(f["winner"] for f in folds)),
            "mean_outer_auc":float(np.mean(values)),"sd_outer_auc":float(np.std(values)),
            "note":"Training-partition-only supplementary analysis; not used to change frozen test choices."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--out",type=Path,default=Path("results/nested_cv.json"))
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    r=nested_audit(a.data,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2))
