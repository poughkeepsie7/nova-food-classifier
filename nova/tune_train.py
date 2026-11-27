"""WHAT: Tune and fit the tabular and ingredient-text classifiers.
WHY: Grouped cross-validation selects parameters independently of the test set.
INPUTS: Train matrices and ingredient text. OUTPUTS: Bundles and tuning logs.
RUN: python tune_train.py --mode fast
KEY DECISIONS:
- Fit classical gradient boosting on a capped stratified subset for cost.
- Use a common grouped CV split to make tuning comparisons reproducible.
"""

import joblib
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression

import config
from features import TextFeaturizer, load_training
from metrics import macro_f1
from models import MODEL_NAMES, TUNABLE, build_model, default_params, fit_model, predict_proba, suggest_params
from split import group_folds, load_split
from utils import Timer, atomic_path, cli_parser, log, sample_indices, save_json, save_table, seed_everything, write_summary


def cv_scores(factory, X, y, folds, balanced=False) -> list:
    """Fit fresh estimators on each fold and return validation macro-F1 scores."""
    scores = []
    for train, valid in folds:
        model = fit_model(factory(), X[train], y[train], balanced)
        scores.append(macro_f1(y[valid], predict_proba(model, X[valid]).argmax(axis=1)))
    return scores


def optimize(name, objective, fallback) -> tuple:
    """Run seeded Optuna trials and persist parameters and the trial history."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.SEED))

    def guarded(trial):
        """Log failed trials and make them ineligible for parameter selection."""
        try:
            return objective(trial)
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            log("tune_train", f"{name} trial {trial.number} failed: {exc}")
            return 0.0

    study.optimize(guarded, n_trials=config.n_trials(name))
    valid = [trial for trial in study.trials if trial.value is not None and "error" not in trial.user_attrs]
    best = max(valid, key=lambda trial: trial.value, default=None)
    params, score = (best.params, best.value) if best else (fallback, np.nan)
    save_json(params, config.res_dir() / "best_params" / f"{name}.json")
    save_table(study.trials_dataframe(), f"tuning/{name}_trials")
    return params, score


def save_bundle(name, model, feature_set, params, elapsed, n_train, **extras) -> None:
    """Publish an estimator and its input contract as a mode-specific bundle."""
    bundle = dict(name=name, model=model, feature_set=feature_set, params=params,
                  train_time_s=elapsed, n_train=n_train, **extras)
    with atomic_path(config.mod_dir() / f"{name}.joblib") as temp:
        joblib.dump(bundle, temp)


def _train_tabular(name, X, y, tune, folds) -> str:
    """Tune and fit one tabular classifier and return its summary line."""
    log("tune_train", f"Training {name}")
    params, score = default_params(name), np.nan
    if name in TUNABLE:
        X_tune, y_tune = X[tune], y[tune]

        def objective(trial):
            """Score one candidate using the tuning subset's grouped folds."""
            candidate = suggest_params(name, trial)
            return np.mean(cv_scores(lambda: build_model(name, candidate), X_tune, y_tune, folds, candidate["balanced"]))

        params, score = optimize(name, objective, params)
    if name == "gradient_boosting":
        sample = sample_indices(y, config.cfg()["gb_rows"])
        X, y = X[sample], y[sample]
        log("tune_train", f"Classical gradient boosting final fit uses {len(y):,} stratified rows")
    with Timer() as timing:
        model = fit_model(build_model(name, params), X, y, params["balanced"])
    save_bundle(name, model, "FULL", params, timing.elapsed, len(y))
    return f"- {name} | CV macro-F1 {score:.4f} | {timing.elapsed:.2f} s on {len(y):,} rows | `{params}`"


def _train_text(y, tune, folds) -> str:
    """Fit TF-IDF and tune the text classifier without reading test ingredients."""
    name = "tfidf_logreg"
    log("tune_train", f"Training {name}")
    train = load_split("train")
    builder = TextFeaturizer().fit(train)
    X = builder.transform(train)
    X_tune, y_tune = X[tune], y[tune]

    def estimator(params):
        """Build the ingredient-text classifier for a parameter candidate."""
        return LogisticRegression(max_iter=2000, solver="saga", random_state=config.SEED, **params)

    def objective(trial):
        """Score one text candidate using grouped training folds."""
        params = {"C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                  "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
        return np.mean(cv_scores(lambda: estimator(params), X_tune, y_tune, folds))

    params, score = optimize(name, objective, {"C": 1., "class_weight": None})
    with Timer() as timing:
        model = fit_model(estimator(params), X, y, False)
    save_bundle(name, model, "TEXT", params, timing.elapsed, len(y), text_featurizer=builder)
    return f"- {name} | CV macro-F1 {score:.4f} | {timing.elapsed:.2f} s on {len(y):,} rows | `{params}`"


def main(mode: str, model_names=None) -> None:
    """Train all models or an explicit subset, always including the text model."""
    config.set_mode(mode)
    seed_everything()
    names = list(MODEL_NAMES if model_names is None else model_names)
    unknown = set(names) - set(MODEL_NAMES) - {"tfidf_logreg"}
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(sorted(unknown))}")
    matrices = load_training()
    X, y, groups = (matrices[key] for key in ("X_train", "y_train", "groups_train"))
    tune = sample_indices(y, config.cfg()["tune_rows"])
    folds = group_folds(y[tune], groups[tune], config.cfg()["cv_folds"])
    lines = [_train_tabular(name, X, y, tune, folds) for name in dict.fromkeys(names) if name != "tfidf_logreg"]
    lines.append(_train_text(y, tune, folds))
    summary = "tune_train" if set(MODEL_NAMES) <= set(names) else "tune_train_selected"
    write_summary(summary, lines)


if __name__ == "__main__":
    parser = cli_parser(__doc__.splitlines()[0])
    parser.add_argument("--models", help="Comma-separated subset of tabular models")
    args = parser.parse_args()
    main(args.mode, [name.strip() for name in args.models.split(",")] if args.models else None)
