"""WHAT: Compare logistic regression with and without PCA.
WHY: Variance retained by PCA and predictive performance answer different questions.
INPUTS: Train matrices. OUTPUTS: Two bundles, variance, sweep and loading plots.
RUN: python pca_experiment.py --mode fast
KEY DECISIONS:
- Fit preprocessing inside each CV fold and keep all diagnostics in train.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import load_builder, load_training
from models import fit_model
from split import group_folds
from tune_train import cv_scores, optimize, save_bundle
from utils import Timer, cli_parser, log, sample_indices, save_fig, save_table, seed_everything, write_summary
from matplotlib import pyplot as plt


def _preprocessing():
    """Return fresh median-imputation and standardization steps."""
    return [("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]


def _pipeline(k=None, C=1.0, class_weight=None):
    """Build a fresh logistic pipeline with optional PCA."""
    steps = _preprocessing()
    if k is not None:
        steps.append(("pca", PCA(n_components=k, random_state=config.SEED)))
    steps.append(("clf", LogisticRegression(max_iter=2000, C=C, class_weight=class_weight, random_state=config.SEED)))
    return Pipeline(steps)


def _variance(X, names):
    """Save the variance spectrum and PC loadings, returning threshold dimensions."""
    scaled = Pipeline(_preprocessing()).fit_transform(X)
    pca = PCA(svd_solver="full", random_state=config.SEED).fit(scaled)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    components = np.arange(1, len(ratio) + 1)
    thresholds = {level: min(len(ratio), int(np.searchsorted(cumulative, level)) + 1) for level in (.80, .90, .95, .99)}
    save_table(pd.DataFrame(dict(component=components, explained_variance_ratio=ratio, cumulative=cumulative)), "pca_variance")
    fig, ax = plt.subplots()
    ax.plot(components[:50], ratio[:50], marker=".")
    ax.set(xlabel="Component", ylabel="Explained variance ratio", title="PCA scree plot")
    save_fig(fig, "pca", "scree")
    fig, ax = plt.subplots()
    ax.plot(components, cumulative)
    for level, k in thresholds.items():
        ax.axhline(level, color="grey", ls=":", lw=.8)
        ax.annotate(f"{level:.0%}: {k}", (k, level), xytext=(4, -9), textcoords="offset points")
    ax.set(xlabel="Number of components", ylabel="Cumulative variance explained", ylim=(0, 1.06))
    save_fig(fig, "pca", "cumulative_variance")
    for i, values in enumerate(pca.components_[:3], 1):
        top = np.argsort(np.abs(values))[-15:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(np.asarray(names)[top], values[top], color=np.where(values[top] < 0, "#ca6245", "#317892"))
        ax.set(xlabel="Signed loading", title=f"PC{i} largest absolute loadings")
        save_fig(fig, "pca", f"loadings_pc{i}")
    return thresholds


def _sweep(X, y, folds, k95):
    """Compare candidate dimensions and return the strongest grouped CV score's dimension."""
    dimensions = sorted({k for k in (2, 5, 10, 20, 50, 100, 200, k95)
                         if k < X.shape[1] and k <= min(len(train) for train, _ in folds)})
    if not dimensions:
        raise ValueError("Too few training rows or features for a two-component PCA sweep")
    rows = []
    for k in [*dimensions, None]:
        with Timer() as timing:
            score = np.mean(cv_scores(lambda: _pipeline(k, C=1., class_weight="balanced"), X, y, folds))
        rows.append(dict(components=str(k) if k else "No PCA", cv_macro_f1=score, fit_time_s=timing.elapsed))
    table = pd.DataFrame(rows)
    save_table(table, "pca_sweep")
    fig, ax = plt.subplots()
    ax.plot(dimensions, table["cv_macro_f1"].iloc[:-1], marker="o")
    ax.axhline(table["cv_macro_f1"].iloc[-1], ls="--", label="Without PCA")
    ax.set(xscale="log", xlabel="Number of components", ylabel="Grouped CV macro-F1")
    ax.legend()
    save_fig(fig, "pca", "f1_vs_components")
    return dimensions[int(table["cv_macro_f1"].iloc[:-1].idxmax())]


def _nutrition_map(X, y, mask):
    """Save a two-component map fitted on sampled training nutrition features."""
    sample = sample_indices(y, config.cfg()["analysis_rows"])
    pipe = Pipeline([*_preprocessing(), ("pca", PCA(n_components=2, random_state=config.SEED))])
    coords = pipe.fit_transform(X[sample][:, mask])
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, name in enumerate(config.CLASS_NAMES):
        ax.scatter(*coords[y[sample] == i].T, s=8, alpha=.4, label=name)
    ax.set(xlabel="PC1", ylabel="PC2", title="Training products using nutrition features")
    ax.legend()
    save_fig(fig, "pca", "nutrition_pc1_pc2")


def main(mode: str) -> None:
    """Run train-only PCA comparisons, fit both models and save their bundles."""
    config.set_mode(mode)
    seed_everything()
    matrices, builder = load_training(), load_builder()
    X, y, groups = (matrices[key] for key in ("X_train", "y_train", "groups_train"))
    indices = sample_indices(y, config.cfg()["tune_rows"])
    Xt, yt = X[indices], y[indices]
    folds = group_folds(yt, groups[indices], config.cfg()["cv_folds"])
    thresholds = _variance(Xt, builder.feature_names_)
    k_best = _sweep(Xt, yt, folds, thresholds[.95])
    lines = ["- Components by variance threshold: " + ", ".join(f"{level:.0%} = {k}" for level, k in thresholds.items()),
             f"- Best sweep dimension: {k_best}."]
    for name, k in [("logreg", None), ("pca_logreg", k_best)]:
        def objective(trial):
            """Compare one regularization setting on the grouped CV folds."""
            C = trial.suggest_float("C", 1e-3, 1e2, log=True)
            weight = trial.suggest_categorical("class_weight", [None, "balanced"])
            return np.mean(cv_scores(lambda: _pipeline(k, C, weight), Xt, yt, folds))

        params, score = optimize(name, objective, {"C": 1., "class_weight": None})
        with Timer() as timing:
            model = fit_model(_pipeline(k, **params), X, y, False)
        bundle_params = dict(params, n_components=k) if k is not None else params
        save_bundle(name, model, "PCA", bundle_params, timing.elapsed, len(y))
        lines.append(f"- {name}: tuned CV macro-F1 {score:.4f}, final fit {timing.elapsed:.2f} s.")
    _nutrition_map(X, y, builder.group_mask(["N"]))
    write_summary("pca", lines)
    log("pca", f"Saved both linear models with best PCA dimension {k_best}")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
