import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, mean_absolute_error, mean_squared_error, r2_score)

def classification_metrics(y, p, threshold=.5):
    pred = (p >= threshold).astype(int)
    return {"accuracy":accuracy_score(y,pred), "precision":precision_score(y,pred,zero_division=0),
        "recall":recall_score(y,pred,zero_division=0), "f1":f1_score(y,pred,zero_division=0),
        "roc_auc":roc_auc_score(y,p), "average_precision":average_precision_score(y,p),
        "brier":brier_score_loss(y,p), "log_loss":log_loss(y,p,labels=[0,1]),
        "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def select_threshold(y,p):
    # Predeclared grid; tie break nearest 0.5 then lower threshold.
    grid = np.arange(1,20)/20
    return float(max(grid, key=lambda t:(f1_score(y,p>=t,zero_division=0),-abs(t-.5),-t)))

def regression_metrics(y,p):
    return {"mae":mean_absolute_error(y,p), "rmse":float(np.sqrt(mean_squared_error(y,p))),
            "r2":r2_score(y,p)}

def auc_interval(y,p,seed,iterations=1000):
    # Stratified bootstrap, conditional on fixed test predictions.
    rng=np.random.default_rng(seed)
    y=np.asarray(y)
    a,b=np.flatnonzero(y==0),np.flatnonzero(y==1)
    samples=[]
    for _ in range(iterations):
        idx=np.r_[rng.choice(a,len(a)),rng.choice(b,len(b))]
        samples.append(roc_auc_score(y[idx],p[idx]))
    return np.quantile(samples,[.025,.975]).tolist()
