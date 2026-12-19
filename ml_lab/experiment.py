"""Run fixed-protocol experiments; write aggregate results and plots."""
import argparse
import itertools
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score, roc_curve, precision_recall_curve, silhouette_score, adjusted_rand_score, log_loss
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from .data import load_data, split_indices, DEFAULT_DATA
from .models import classification_candidates, pipeline, preprocess
from .metrics import classification_metrics, select_threshold, regression_metrics, auc_interval

def classification(X,y,seed,out):
    tr,va,te=split_indices(len(X),seed,y)
    xt,xv,xs=[X.iloc[i] for i in (tr,va,te)]
    yt,yv,ys=[y.iloc[i] for i in (tr,va,te)]
    cv=StratifiedKFold(5,shuffle=True,random_state=seed)
    fitted, reports={},{}
    for name,(est,grid) in classification_candidates(X.columns,seed).items():
        search=GridSearchCV(est,grid,cv=cv,scoring="roc_auc",n_jobs=1,error_score="raise")
        search.fit(xt,yt)
        fitted[name]=search.best_estimator_
        i=search.best_index_
        reports[name]={"cv_auc_mean":float(search.best_score_),
                       "cv_auc_sd":float(search.cv_results_["std_test_score"][i]),
                       "best_params":search.best_params_,
                       "grid_candidates":len(search.cv_results_["params"])}
        if name=="logistic_pca95":
            reports[name]["components"]=int(search.best_estimator_.named_steps["reduce"].n_components_)
            reports[name]["variance_retained"]=float(search.best_estimator_.named_steps["reduce"].explained_variance_ratio_.sum())
    winner=max((n for n in fitted if n!="dummy"),key=lambda n:reports[n]["cv_auc_mean"])
    raw=fitted[winner]
    calibrated=CalibratedClassifierCV(clone(raw),method="sigmoid",cv=cv,ensemble=False)
    calibrated.fit(xt,yt)
    variants={"raw":raw,"sigmoid":calibrated}
    val_probs={n:m.predict_proba(xv)[:,1] for n,m in variants.items()}
    chosen=min(variants,key=lambda n:log_loss(yv,val_probs[n],labels=[0,1]))
    threshold=select_threshold(yv,val_probs[chosen])
    # Selection ends here. Test data never drives model, calibration or threshold choice.
    model=variants[chosen]
    p=model.predict_proba(xs)[:,1]
    for n,m in fitted.items():
        reports[n]["test"]=classification_metrics(ys,m.predict_proba(xs)[:,1])
    calibration={n:{"validation":classification_metrics(yv,val_probs[n]),
                    "test":classification_metrics(ys,m.predict_proba(xs)[:,1])}
                 for n,m in variants.items()}
    scores=classification_metrics(ys,p,threshold)
    importance=permutation_importance(model,xs,ys,scoring="roc_auc",n_repeats=20,random_state=seed,n_jobs=1)
    imp=sorted([{"feature":c,"mean_auc_drop":float(a),"sd":float(b)} for c,a,b in zip(X.columns,importance.importances_mean,importance.importances_std)],key=lambda v:-v["mean_auc_drop"])
    missing=xs.copy()
    for col in ["ca","thal"]: missing[col]=np.nan
    subgroup={}
    for sex in sorted(xs.sex.unique()):
        mask=(xs.sex==sex).to_numpy()
        if len(np.unique(ys.to_numpy()[mask]))==2:
            subgroup[str(int(sex))]={"n":int(mask.sum()),**classification_metrics(ys.to_numpy()[mask],p[mask],threshold)}
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for name,m in fitted.items():
        pred=m.predict_proba(xs)[:,1]
        fpr,tpr,_=roc_curve(ys,pred)
        prec,rec,_=precision_recall_curve(ys,pred)
        axes[0,0].plot(fpr,tpr,label=name)
        axes[0,1].step(rec,prec,where="post",label=name)
    axes[0,0].set(xlabel="False positive rate",ylabel="True positive rate",title="Locked test ROC")
    axes[0,1].set(xlabel="Recall",ylabel="Precision",title="Locked test precision–recall")
    for ax in axes[0]: ax.legend(fontsize=7)
    for name,m in variants.items():
        frac,mean=calibration_curve(ys,m.predict_proba(xs)[:,1],n_bins=5,strategy="quantile")
        axes[1,0].plot(mean,frac,"o-",label=name)
    axes[1,0].plot([0,1],[0,1],"k--")
    axes[1,0].set(xlabel="Mean predicted probability",ylabel="Observed fraction",title="Calibration (5 quantile bins)")
    axes[1,0].legend()
    cm=np.asarray(scores["confusion_matrix"])
    axes[1,1].imshow(cm,cmap="Blues")
    for i,j in itertools.product(range(2),repeat=2): axes[1,1].text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    axes[1,1].set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual",title=f"Selected model at threshold {threshold:.2f}")
    fig.tight_layout(); fig.savefig(out/"classification.png",dpi=140); plt.close(fig)
    thresholds=np.arange(1,20)/20
    threshold_grid=[{"threshold":float(t),"f1":f1_score(yv,val_probs[chosen]>=t,zero_division=0),
                     "precision":precision_score(yv,val_probs[chosen]>=t,zero_division=0),
                     "recall":recall_score(yv,val_probs[chosen]>=t,zero_division=0)} for t in thresholds]
    fig,ax=plt.subplots(figsize=(6,4))
    for metric in ["f1","precision","recall"]:
        ax.plot(thresholds,[q[metric] for q in threshold_grid],label=metric)
    ax.axvline(threshold,ls="--",color="black",label="Selected threshold")
    ax.set(xlabel="Threshold",ylabel="Validation metric",title="Validation-only threshold analysis")
    ax.legend();fig.tight_layout();fig.savefig(out/"threshold.png",dpi=140);plt.close(fig)
    return {"threshold_grid":threshold_grid,"split_sizes":[len(tr),len(va),len(te)],"positive_counts":[int(y.iloc[i].sum()) for i in (tr,va,te)],
            "models":reports,"selected_model":winner,"selected_calibration":chosen,
            "calibration":calibration,"threshold":threshold,"selected_test":scores,
            "test_auc_bootstrap_95":auc_interval(ys,p,seed),
            "permutation_importance":imp,"missing_ca_thal_test":classification_metrics(ys,model.predict_proba(missing)[:,1],threshold),
            "sex_subgroups":subgroup}

def regression(X,seed,out):
    y=X["chol"]; X=X.drop(columns="chol")
    tr,va,te=split_indices(len(X),seed)
    cv=KFold(5,shuffle=True,random_state=seed)
    models={"mean":(DummyRegressor(strategy="mean"),{}),"linear":(LinearRegression(),{}),
            "ridge":(Ridge(),{"model__alpha":[.1,1,10,100,1000]})}
    report={}
    for name,(est,grid) in models.items():
        search=GridSearchCV(pipeline(X.columns,est),grid,cv=cv,scoring="neg_mean_absolute_error",error_score="raise")
        search.fit(X.iloc[tr],y.iloc[tr])
        report[name]={"cv_mae":-float(search.best_score_),"params":search.best_params_,
                      "validation":regression_metrics(y.iloc[va],search.predict(X.iloc[va])),
                      "test":regression_metrics(y.iloc[te],search.predict(X.iloc[te]))}
    # Correlation is descriptive, restricted to continuous numeric inputs on training records.
    numeric=X.iloc[tr][["age","trestbps","thalach","oldpeak"]].assign(chol=y.iloc[tr])
    corr=numeric.corr()
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    ax.set(xticks=range(len(corr)),yticks=range(len(corr)),xticklabels=corr.columns,yticklabels=corr.columns,title="Training-only numeric Pearson correlations")
    for i,j in itertools.product(range(len(corr)),repeat=2): ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/"regression_correlation.png",dpi=140);plt.close(fig)
    return {"split_sizes":[len(tr),len(va),len(te)],"models":report,
            "selected_model":min(report,key=lambda n:report[n]["cv_mae"]),
            "train_numeric_chol_correlations":corr["chol"].drop("chol").to_dict()}

def clustering(X,seed,out):
    tr,va,te=split_indices(len(X),seed)
    xt,xv,xs=[X.iloc[i] for i in (tr,va,te)]
    prep=preprocess(X.columns).fit(xt)
    a,b,c=[prep.transform(q) for q in (xt,xv,xs)]
    pca=PCA(n_components=.95,svd_solver="full").fit(a)
    rng=np.random.default_rng(seed)
    boot_indices=[rng.choice(len(a),len(a),replace=True) for _ in range(12)]
    reports={}
    for name,(u,v,w) in {"encoded":(a,b,c),"pca95":(pca.transform(a),pca.transform(b),pca.transform(c))}.items():
        fits={}
        for k in range(2,9):
            model=KMeans(n_clusters=k,n_init=20,random_state=seed).fit(u)
            labels=model.predict(v)
            fits[k]=(model,float(silhouette_score(v,labels)) if 1<len(set(labels))<len(labels) else -1.)
        best=max(fits,key=lambda k:fits[k][1])
        model= fits[best][0]
        # Refit the entire train-only preprocessing/PCA/clustering pipeline per bootstrap.
        labels=[]
        for j,idx in enumerate(boot_indices):
            bp=preprocess(X.columns).fit(xt.iloc[idx])
            bu,bv=bp.transform(xt.iloc[idx]),bp.transform(xv)
            if name=="pca95":
                pc=PCA(n_components=.95,svd_solver="full").fit(bu)
                bu,bv=pc.transform(bu),pc.transform(bv)
            labels.append(KMeans(n_clusters=best,n_init=20,random_state=seed+j).fit(bu).predict(bv))
        stability=[adjusted_rand_score(x,z) for x,z in itertools.combinations(labels,2)]
        test_labels=model.predict(w)
        reports[name]={"validation_grid":[{"k":k,"silhouette":s,"train_inertia":float(m.inertia_)} for k,(m,s) in fits.items()],
                       "selected_k":best,"test_silhouette":float(silhouette_score(w,test_labels)) if 1<len(set(test_labels))<len(test_labels) else None,
                       "test_cluster_sizes":np.bincount(test_labels,minlength=best).tolist(),
                       "bootstrap_validation_pairwise_ari_mean":float(np.mean(stability)),
                       "bootstrap_validation_pairwise_ari_sd":float(np.std(stability))}
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    axes=axes.ravel()
    for name,r in reports.items():
        axes[0].plot([i["k"] for i in r["validation_grid"]],[i["silhouette"] for i in r["validation_grid"]],"o-",label=name)
    axes[0].set(xlabel="k",ylabel="Validation silhouette",title="Cluster selection");axes[0].legend()
    axes[1].plot(range(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_),"o-")
    axes[1].axhline(.95,ls="--",color="gray");axes[1].set(xlabel="Components",ylabel="Cumulative variance",title="95% PCA (training)")
    for name,r in reports.items():
        entries=r["validation_grid"]
        # Inertia curves are normalized by k=2 baseline; scales differ across representations.
        axes[2].plot([i["k"] for i in entries],[i["train_inertia"]/entries[0]["train_inertia"] for i in entries],"o-",label=name)
    axes[2].set(xlabel="k",ylabel="Inertia / inertia at k=2",title="Training elbow (descriptive)");axes[2].legend()
    for label in sorted(set(test_labels)):
        axes[3].scatter(w[test_labels==label,0],w[test_labels==label,1],s=20,label=f"Cluster {label}")
    axes[3].legend()
    axes[3].set(xlabel="PC1",ylabel="PC2",title="PCA model: held-out clusters (2D view)")
    fig.tight_layout();fig.savefig(out/"clustering.png",dpi=140);plt.close(fig)
    return {"split_sizes":[len(tr),len(va),len(te)],"encoded_dimensions":a.shape[1],"pca_components":int(pca.n_components_),
            "pca_variance":float(pca.explained_variance_ratio_.sum()),"representations":reports}

def run(data=DEFAULT_DATA,out=Path("results"),seed=42):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    X,y,audit=load_data(data)
    with threadpool_limits(limits=1):
        report={"seed":seed,"environment":{"python":platform.python_version(),"platform":platform.platform(),
                    "numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__},
                "data":audit,"classification":classification(X,y,seed,out),
                "regression":regression(X,seed,out),"clustering":clustering(X,seed,out)}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    r=run(args.data,args.out,args.seed)
    print(json.dumps({"classification":r["classification"]["selected_test"],"regression":r["regression"]["selected_model"],
                      "clustering":r["clustering"]["representations"]},indent=2))
