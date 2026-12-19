import json
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from ml_lab.data import load_data, split_indices, DEFAULT_DATA, FEATURES
from ml_lab.models import preprocess, pipeline, classification_candidates
from ml_lab.metrics import classification_metrics, select_threshold, regression_metrics, auc_interval
from ml_lab.demo import validate_sample, SYNTHETIC, demo
from ml_lab.experiment import run

def test_source_data():
    X,y,audit=load_data()
    assert X.shape==(303,13)
    assert y.value_counts().to_dict()=={0:164,1:139}
    assert sum(audit["missing"].values())==6
    assert audit["sha256"]=="a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
    assert "num" not in X

@pytest.mark.parametrize("stratified",[True,False])
def test_splits(stratified):
    X,y,_=load_data()
    args=(len(X),42,y if stratified else None)
    splits=split_indices(*args)
    assert [len(a) for a in splits]==[181,61,61]
    assert len(set(np.concatenate(splits)))==len(X)
    assert all(np.array_equal(a,b) for a,b in zip(splits,split_indices(*args)))
    if stratified:
        assert all(abs(y.iloc[i].mean()-y.mean())<.02 for i in splits)

@pytest.mark.parametrize("defect",["duplicate","target","category","infinity","missing_chol","shape"])
def test_invalid_data(tmp_path,defect):
    d=pd.read_csv(DEFAULT_DATA,header=None)
    if defect=="duplicate": d=pd.concat([d,d.iloc[:1]])
    elif defect=="target": d.iloc[0,13]=5
    elif defect=="category": d.iloc[0,2]=99
    elif defect=="infinity": d[0]=d[0].astype(float);d.iloc[0,0]=float("inf")
    elif defect=="missing_chol": d.iloc[0,4]=np.nan
    elif defect=="shape": d=d.iloc[:,:13]
    p=tmp_path/"invalid.csv";d.to_csv(p,index=False,header=False)
    with pytest.raises(ValueError): load_data(p)

def test_train_only_transform():
    X,y,_=load_data()
    tr,va,te=split_indices(len(X),42,y)
    prep=preprocess(X.columns).fit(X.iloc[tr])
    scaler=prep.named_transformers_["numeric"].named_steps["scale"]
    assert scaler.mean_[0]==pytest.approx(X.iloc[tr].age.mean())
    orig=scaler.mean_.copy()
    changed=X.iloc[te].copy();changed["age"]=10**6
    prep.transform(changed)
    np.testing.assert_array_equal(orig,scaler.mean_)

@pytest.mark.parametrize("reduction",[None,"pca","selection"])
def test_pipeline_reductions(reduction):
    X,y,_=load_data()
    tr,_,te=split_indices(len(X),42,y)
    est=pipeline(X.columns,LogisticRegression(max_iter=2000),reduction=reduction).fit(X.iloc[tr],y.iloc[tr])
    p=est.predict_proba(X.iloc[te])
    np.testing.assert_allclose(p.sum(axis=1),1)
    if reduction=="pca": assert est.named_steps["reduce"].explained_variance_ratio_.sum()>=.95

def test_all_candidates_cloneable():
    X,_,_=load_data()
    for est,grid in classification_candidates(X.columns,42).values():
        clone(est)
        assert set(grid)<=set(est.get_params())

def test_metrics_and_threshold():
    y=np.array([0,0,1,1]); p=np.array([.1,.2,.4,.9])
    assert classification_metrics(y,p)["confusion_matrix"]==[[2,0],[1,1]]
    assert classification_metrics(y,p,select_threshold(y,p))["f1"]==1.
    assert auc_interval(y,p,42,20)==[1.,1.]
    assert regression_metrics(np.array([2.,4.]),np.array([2.,4.]))=={"mae":0.,"rmse":0.,"r2":1.}

@pytest.mark.parametrize("key,val",[("cp",99),("age",float("inf")),("age",None),("sex",True)])
def test_demo_validation(key,val):
    with pytest.raises(ValueError): validate_sample({**SYNTHETIC,key:val})

def test_demo_missing_allowed():
    assert validate_sample({**SYNTHETIC,"ca":None}).shape==(1,13)
    with pytest.raises(ValueError): validate_sample({**SYNTHETIC,"extraneous":1})

def test_end_to_end(tmp_path):
    r=run(out=tmp_path)
    assert r["classification"]["selected_model"] in r["classification"]["models"]
    c=r["classification"]
    assert c["selected_model"]==max((k for k in c["models"] if k!="dummy"),key=lambda k:c["models"][k]["cv_auc_mean"])
    assert sum(map(sum,c["selected_test"]["confusion_matrix"]))==61
    assert 0<=c["selected_test"]["roc_auc"]<=1
    assert r["clustering"]["pca_variance"]>=.95
    assert all(n["selected_k"] in range(2,9) for n in r["clustering"]["representations"].values())
    assert set(r["regression"]["models"])=={"mean","linear","ridge"}
    assert json.loads((tmp_path/"report.json").read_text())["data"]==r["data"]
    for name in ["classification.png","threshold.png","regression_correlation.png","clustering.png"]:
        assert (tmp_path/name).stat().st_size>0
    assert 0<=demo(tmp_path/"report.json")["model_output_class_1"]<=1

def test_frozen_report_provenance():
    path=DEFAULT_DATA.parents[1]/"results"/"report.json"
    r=json.loads(path.read_text())
    assert r["data"]["sha256"]==load_data()[2]["sha256"]
    assert r["classification"]["split_sizes"]==[181,61,61]
    assert r["classification"]["selected_calibration"] in {"raw","sigmoid"}

def test_nested_cv_partition_contract():
    # Assert outer folds are disjoint and never access the primary validation/test records.
    from sklearn.model_selection import StratifiedKFold
    X,y,_=load_data()
    tr,va,te=split_indices(len(X),42,y)
    outer=StratifiedKFold(5,shuffle=True,random_state=43)
    held=[]
    for fit,assessment in outer.split(X.iloc[tr],y.iloc[tr]):
        assert not set(tr[fit]) & set(tr[assessment])
        assert not set(tr[assessment]) & set(np.r_[va,te])
        held.extend(tr[assessment])
    assert sorted(held)==sorted(tr)
