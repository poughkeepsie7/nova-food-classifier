"""WHAT: Build classifiers and align their probability outputs.
WHY: Model libraries differ in preprocessing and class-order conventions.
INPUTS: Hyperparameters and feature matrices. OUTPUTS: Fitted classifiers and probabilities.
RUN: Import from a training or evaluation script.
KEY DECISIONS:
- Keep imputation inside pipelines so each CV fold learns its own medians.
"""

import os

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import config
from utils import load_json

MODEL_NAMES = ["majority", "stratified_dummy", "decision_tree", "random_forest", "adaboost", "gradient_boosting",
               "hist_gradient_boosting", "xgboost", "lightgbm", "catboost"]
TUNABLE = MODEL_NAMES[2:]
DEFAULTS = {
    "decision_tree": dict(max_depth=15, min_samples_leaf=10, criterion="gini", ccp_alpha=.0001),
    "random_forest": dict(n_estimators=250, max_depth=20, max_features="sqrt", min_samples_leaf=5),
    "adaboost": dict(n_estimators=150, learning_rate=.1, depth=2),
    "gradient_boosting": dict(n_estimators=200, learning_rate=.08, max_depth=3, subsample=.8),
    "hist_gradient_boosting": dict(max_iter=250, learning_rate=.08, max_leaf_nodes=50, min_samples_leaf=30, l2_regularization=.01),
    "xgboost": dict(n_estimators=400, learning_rate=.08, max_depth=6, min_child_weight=4, subsample=.8, colsample_bytree=.7, reg_lambda=1.),
    "lightgbm": dict(n_estimators=400, learning_rate=.08, num_leaves=63, min_child_samples=30, subsample=.8, colsample_bytree=.7, reg_lambda=1.),
    "catboost": dict(iterations=400, learning_rate=.08, depth=6, l2_leaf_reg=3.),
}


def default_params(name: str) -> dict:
    """Return independent default parameters for a supported classifier."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown classifier: {name}")
    return {"balanced": False, **DEFAULTS.get(name, {})}


def suggest_params(name: str, trial) -> dict:
    """Sample the specified parameter space for one Optuna trial."""
    cat, integer, real = trial.suggest_categorical, trial.suggest_int, trial.suggest_float
    balanced = cat("balanced", [False, True])
    if name == "decision_tree":
        params = dict(max_depth=integer("max_depth", 2, 40), min_samples_leaf=integer("min_samples_leaf", 1, 200, log=True),
                      criterion=cat("criterion", ["gini", "entropy"]), ccp_alpha=real("ccp_alpha", 1e-6, 1e-2, log=True))
    elif name == "random_forest":
        params = dict(n_estimators=integer("n_estimators", 100, 500, step=50), max_depth=cat("max_depth", [None, 10, 20, 30]),
                      max_features=cat("max_features", ["sqrt", "log2", .2, .4]), min_samples_leaf=integer("min_samples_leaf", 1, 20))
    elif name == "adaboost":
        params = dict(n_estimators=integer("n_estimators", 50, 400), learning_rate=real("learning_rate", .01, 1., log=True),
                      depth=integer("depth", 1, 4))
    elif name == "gradient_boosting":
        params = dict(n_estimators=integer("n_estimators", 100, 400), learning_rate=real("learning_rate", .02, .3, log=True),
                      max_depth=integer("max_depth", 2, 5), subsample=real("subsample", .6, 1.))
    elif name == "hist_gradient_boosting":
        params = dict(max_iter=integer("max_iter", 100, 600), learning_rate=real("learning_rate", .02, .3, log=True),
                      max_leaf_nodes=integer("max_leaf_nodes", 15, 127), min_samples_leaf=integer("min_samples_leaf", 10, 100),
                      l2_regularization=real("l2_regularization", 1e-6, 1., log=True))
    elif name in ("xgboost", "lightgbm"):
        params = dict(n_estimators=integer("n_estimators", 200, 800), learning_rate=real("learning_rate", .02, .3, log=True),
                      subsample=real("subsample", .6, 1.), colsample_bytree=real("colsample_bytree", .4, 1.),
                      reg_lambda=real("reg_lambda", 1e-3, 10., log=True))
        if name == "xgboost":
            params.update(max_depth=integer("max_depth", 3, 10), min_child_weight=integer("min_child_weight", 1, 10))
        else:
            params.update(num_leaves=integer("num_leaves", 15, 255, log=True), min_child_samples=integer("min_child_samples", 5, 100))
    elif name == "catboost":
        params = dict(iterations=integer("iterations", 200, 800), learning_rate=real("learning_rate", .02, .3, log=True),
                      depth=integer("depth", 4, 8), l2_leaf_reg=real("l2_leaf_reg", 1., 10., log=True))
    else:
        raise ValueError(f"Model has no search space: {name}")
    return dict(params, balanced=balanced)


def build_model(name: str, params: dict):
    """Construct a seeded estimator, adding imputation where it is needed."""
    params = {key: value for key, value in params.items() if key != "balanced"}
    seed = config.SEED
    jobs = int(os.environ.get("NOVA_THREADS", "4" if config.MODE == "smoke" else "-1"))
    if name in ("majority", "stratified_dummy"):
        return DummyClassifier(strategy="most_frequent" if name == "majority" else "stratified", random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(objective="multi:softprob", num_class=4, tree_method="hist", eval_metric="mlogloss",
                             verbosity=0, n_jobs=jobs, random_state=seed, **params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(objective="multiclass", num_class=4, subsample_freq=1, verbosity=-1,
                              n_jobs=jobs, random_state=seed, **params)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(loss_function="MultiClass", verbose=0, allow_writing_files=False,
                                  thread_count=jobs, random_seed=seed, **params)
    if name == "decision_tree":
        clf = DecisionTreeClassifier(random_state=seed, **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(random_state=seed, n_jobs=jobs, **params)
    elif name == "adaboost":
        tree = DecisionTreeClassifier(max_depth=params.pop("depth", 1), random_state=seed)
        clf = AdaBoostClassifier(estimator=tree, random_state=seed, **params)
    elif name == "gradient_boosting":
        clf = GradientBoostingClassifier(random_state=seed, **params)
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("clf", clf)])


def fit_model(model, X, y, balanced: bool):
    """Fit with optional class weights, adapting boosting objectives for missing classes."""
    classes = np.unique(y)
    if len(classes) == 1:
        model = DummyClassifier(strategy="most_frequent")
    elif len(classes) < 4 and type(model).__module__.startswith("xgboost."):
        model.set_params(objective="binary:logistic" if len(classes) == 2 else "multi:softprob",
                         num_class=None if len(classes) == 2 else len(classes),
                         eval_metric="logloss" if len(classes) == 2 else "mlogloss")
        model._nova_classes = classes
        y = np.searchsorted(classes, y)
    elif len(classes) < 4 and type(model).__module__.startswith("lightgbm."):
        model.set_params(objective="binary" if len(classes) == 2 else "multiclass",
                         num_class=1 if len(classes) == 2 else len(classes))
    kwargs = {}
    if balanced:
        key = f"{model.steps[-1][0]}__sample_weight" if isinstance(model, Pipeline) else "sample_weight"
        kwargs[key] = compute_sample_weight("balanced", y)
    return model.fit(X, y, **kwargs)


def predict_proba(model, X) -> np.ndarray:
    """Return probabilities in NOVA order, padding classes absent during fit."""
    probabilities = np.asarray(model.predict_proba(X))
    classes = np.asarray(getattr(model, "_nova_classes", model.classes_), dtype=int).ravel()
    if np.array_equal(classes, np.arange(4)):
        return probabilities
    aligned = np.zeros((len(probabilities), 4), dtype=probabilities.dtype)
    aligned[:, classes] = probabilities
    return aligned


def best_params(name: str) -> dict:
    """Load recorded parameters for a model or use its reproducible defaults."""
    path = config.res_dir() / "best_params" / f"{name}.json"
    return load_json(path) if path.exists() else default_params(name)
