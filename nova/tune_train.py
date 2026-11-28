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
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config
from features import TextFeaturizer, load_training
from metrics import macro_f1
from models import MODEL_NAMES, TUNABLE, build_model, default_params, fit_model, predict_proba, suggest_params
from split import group_folds, load_split
from utils import Timer, atomic_path, cli_parser, load_json, log, sample_indices, save_json, save_table, seed_everything, write_summary


def cv_scores(factory, X, y, folds, balanced=False, workers=1) -> list:
    """Fit fresh estimators on each fold and return validation macro-F1 scores."""

    def score_fold(train, valid):
        """Evaluate one independent training and validation pair."""
        model = fit_model(factory(), X[train], y[train], balanced)
        return macro_f1(y[valid], predict_proba(model, X[valid]).argmax(axis=1))

    if workers > 1:
        return joblib.Parallel(n_jobs=workers, prefer="threads")(
            joblib.delayed(score_fold)(train, valid) for train, valid in folds)
    return [score_fold(train, valid) for train, valid in folds]


def optimize(name, objective, fallback) -> tuple:
    """Run seeded Optuna trials and persist parameters and the trial history."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
    budget = config.n_trials(name)

    def guarded(trial):
        """Log failed trials and make them ineligible for parameter selection."""
        log("tune_train", f"Starting {name} trial {trial.number + 1}/{budget}")
        try:
            return objective(trial)
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            log("tune_train", f"{name} trial {trial.number} failed: {exc}")
            return 0.0

    def report_trial(_, trial):
        """Report progress after each candidate, including longer real-data trials."""
        elapsed = trial.duration.total_seconds() if trial.duration else 0.
        result = "failed" if "error" in trial.user_attrs else f"CV macro-F1 {trial.value:.4f}"
        log("tune_train", f"{name} trial {trial.number + 1}/{budget}: {result} in {elapsed:.1f} s")

    study.optimize(guarded, n_trials=budget, callbacks=[report_trial])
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


def _trial_summary(name, score, elapsed, n_train, params) -> str:
    """Format the same result row for newly trained and restored bundles."""
    return f"- {name} | CV macro-F1 {score:.4f} | {elapsed:.2f} s on {n_train:,} rows | `{params}`"


def _restore_completed(name, since, n_train) -> str | None:
    """Recover a committed model and its trial record from this training attempt."""
    path = config.mod_dir() / f"{name}.joblib"
    if since is None or not path.is_file() or path.stat().st_mtime_ns < since:
        return None
    try:
        bundle = joblib.load(path)
        expected_set = "TEXT" if name == "tfidf_logreg" else "FULL"
        if bundle["name"] != name or bundle["n_train"] != n_train or bundle["feature_set"] != expected_set:
            return None
        if expected_set == "TEXT" and "text_featurizer" not in bundle:
            return None
        params = bundle["params"]
        score = np.nan
        if name in TUNABLE or name == "tfidf_logreg":
            params_path = config.res_dir() / "best_params" / f"{name}.json"
            trial_path = config.res_dir() / "tuning" / f"{name}_trials.csv"
            for record in (params_path, trial_path):
                if not since <= record.stat().st_mtime_ns <= path.stat().st_mtime_ns:
                    return None
            trials = pd.read_csv(trial_path)
            if len(trials) != config.n_trials(name) or params != load_json(params_path):
                return None
            valid = trials["state"].eq("COMPLETE")
            if "user_attrs_error" in trials:
                valid &= trials["user_attrs_error"].isna()
            score = trials.loc[valid, "value"].max()
        line = _trial_summary(name, score, bundle["train_time_s"], n_train, params)
    except Exception as exc:
        log("tune_train", f"Could not reuse {name}: {exc}")
        return None
    log("tune_train", f"Reusing completed {name}")
    return line


def _train_tabular(name, X, y, tune, folds) -> str:
    """Tune and fit one tabular classifier and return its summary line."""
    log("tune_train", f"Training {name}")
    params, score = default_params(name), np.nan
    if name in TUNABLE:
        X_tune, y_tune = X[tune], y[tune]
        workers = 1
        # These estimators build trees serially, so CV folds can use otherwise idle cores.
        if config.MODE != "smoke" and name in {"adaboost", "gradient_boosting"}:
            threads = int(os.environ.get("NOVA_THREADS", "-1"))
            workers = min(len(folds), threads) if threads > 0 else len(folds)

        def objective(trial):
            """Score one candidate using the tuning subset's grouped folds."""
            candidate = suggest_params(name, trial)
            return np.mean(cv_scores(lambda: build_model(name, candidate), X_tune, y_tune, folds, candidate["balanced"], workers))

        params, score = optimize(name, objective, params)
    if name == "gradient_boosting":
        sample = sample_indices(y, config.cfg()["gb_rows"])
        X, y = X[sample], y[sample]
        log("tune_train", f"Classical gradient boosting final fit uses {len(y):,} stratified rows")
    with Timer() as timing:
        model = fit_model(build_model(name, params), X, y, params["balanced"])
    save_bundle(name, model, "FULL", params, timing.elapsed, len(y))
    return _trial_summary(name, score, timing.elapsed, len(y), params)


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
    return _trial_summary(name, score, timing.elapsed, len(y), params)


def main(mode: str, model_names=None, *, resume_since=None) -> None:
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
    if resume_since is not None:
        resume_since = max(resume_since, config.data_path(f"matrices_{mode}.npz").stat().st_mtime_ns)
    lines = []
    for name in dict.fromkeys(names):
        if name == "tfidf_logreg":
            continue
        n_train = min(len(y), config.cfg()["gb_rows"]) if name == "gradient_boosting" else len(y)
        lines.append(_restore_completed(name, resume_since, n_train) or _train_tabular(name, X, y, tune, folds))
    lines.append(_restore_completed("tfidf_logreg", resume_since, len(y)) or _train_text(y, tune, folds))
    summary = "tune_train" if set(MODEL_NAMES) <= set(names) else "tune_train_selected"
    write_summary(summary, lines)


if __name__ == "__main__":
    parser = cli_parser(__doc__.splitlines()[0])
    parser.add_argument("--models", help="Comma-separated subset of tabular models")
    args = parser.parse_args()
    main(args.mode, [name.strip() for name in args.models.split(",")] if args.models else None)
