"""All estimators process raw columns inside a Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile, f_classif, VarianceThreshold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from .data import CATEGORIES

def preprocess(columns, scale=True):
    numeric = [c for c in columns if c not in CATEGORIES]
    categorical = [c for c in columns if c in CATEGORIES]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler() if scale else "passthrough")]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(categories=[CATEGORIES[c] for c in categorical],
                handle_unknown="ignore", sparse_output=False))]), categorical)
    ], remainder="drop", verbose_feature_names_out=False)

def pipeline(columns, model, scale=True, reduction=None):
    steps = [("preprocess", preprocess(columns, scale))]
    if reduction == "pca":
        steps.append(("reduce", PCA(n_components=.95, svd_solver="full")))
    elif reduction == "selection":
        steps.append(("nonconstant", VarianceThreshold()))
        steps.append(("reduce", SelectPercentile(f_classif, percentile=50)))
    steps.append(("model", model))
    return Pipeline(steps)

def classification_candidates(columns, seed):
    lr = lambda: LogisticRegression(solver="liblinear", max_iter=10000, random_state=seed)
    grid = {"model__C": [.01,.1,1,10,100]}
    return {
      "dummy": (pipeline(columns, DummyClassifier(strategy="prior")), {}),
      "logistic": (pipeline(columns, lr()), grid),
      "logistic_unscaled": (pipeline(columns, lr(), scale=False), grid),
      "logistic_pca95": (pipeline(columns, lr(), reduction="pca"), grid),
      "logistic_select50": (pipeline(columns, lr(), reduction="selection"), grid),
      "random_forest": (pipeline(columns, RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=1), scale=False),
                        {"model__max_depth":[3,6,None], "model__min_samples_leaf":[2,5]}),
      "gradient_boosting": (pipeline(columns, GradientBoostingClassifier(random_state=seed), scale=False),
                           {"model__n_estimators":[50,100], "model__max_depth":[1,2,3],
                            "model__learning_rate":[.05,.1]}),
    }
