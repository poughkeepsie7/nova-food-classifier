"""WHAT: Run label, calibration, embedding and generalization diagnostics.
WHY: Held-out aggregate scores miss data quality and deployment differences.
INPUTS: Train/test products, feature matrices and rankings. OUTPUTS: Diagnostic tables and figures.
RUN: python analysis_extra.py --mode fast
KEY DECISIONS:
- Learn calibration on a held-out portion of train with a fresh feature builder.
- Record failures separately so one optional diagnostic cannot block the others.
"""

from inspect import signature

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import config
from evaluate_test import ranked_full_models
from features import FeatureBuilder, load_matrices
from metrics import calibration_bins, expected_calibration_error, macro_f1
from models import best_params, build_model, fit_model, predict_proba
from split import cv_splitter, group_folds, load_split
from utils import cli_parser, ingredient_count_bins, log, sample_indices, save_fig, save_table, seed_everything, write_summary
from matplotlib import pyplot as plt


def _fit(name, params, X, y):
    """Fit one classifier using its selected balancing and hyperparameters."""
    return fit_model(build_model(name, params), X, y, params.get("balanced", False))


class _FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Adapt LightGBM to sklearn CV, calculating balance weights within each fold."""

    def __init__(self, params):
        """Store the cloneable hyperparameter dictionary."""
        self.params = params

    def fit(self, X, y):
        """Fit one model and record the fold's native class list."""
        self.classes_ = np.unique(y)
        self.model_ = _fit("lightgbm", self.params, X, y)
        return self

    def predict_proba(self, X):
        """Return only classes seen in the fold so sklearn can align columns."""
        return predict_proba(self.model_, X)[:, self.classes_]

    def predict(self, X):
        """Predict the highest-probability class in the fold's class ordering."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _label_quality(m, train, test):
    """Flag suspicious train labels with grouped out-of-fold probabilities and retest LightGBM."""
    try:
        from cleanlab.filter import find_label_issues
    except Exception as exc:
        log("extra", f"Warning: skipping label quality because cleanlab could not load: {exc}")
        return f"Label quality skipped: {exc}."
    X, y = m["X_train"], m["y_train"]
    indices = sample_indices(y, config.cfg()["tune_rows"])
    Xt, yt = X[indices], y[indices]
    params = best_params("lightgbm")
    folds = cv_splitter(train.iloc[indices], config.cfg()["cv_folds"])
    classes, encoded = np.unique(yt, return_inverse=True)
    if len(classes) < 2:
        return "Label quality skipped because only one class appears in the tuning sample."
    probabilities = cross_val_predict(_FoldLightGBM(params), Xt, encoded, cv=folds, method="predict_proba")
    flagged = find_label_issues(encoded, probabilities, return_indices_ranked_by="self_confidence", n_jobs=1)
    flagged_mask = np.zeros(len(yt), dtype=bool)
    flagged_mask[flagged] = True
    rows = [("Overall", len(yt), len(flagged))]
    rows.extend((label, int((yt == i).sum()), int((flagged_mask & (yt == i)).sum()))
                for i, label in enumerate(config.CLASS_NAMES))
    table = pd.DataFrame(rows, columns=["class", "n", "flagged"])
    table["flagged_percent"] = 100 * table["flagged"].div(table["n"].where(table["n"] > 0))
    save_table(table, "label_issues_summary")
    top = flagged[:40]
    examples = train.iloc[indices[top]][["code", "product_name", "ingredients_text"]].copy()
    examples["ingredients_text"] = examples["ingredients_text"].str.slice(0, 200)
    labels = np.asarray(config.CLASS_NAMES)
    examples = examples.assign(given_label=labels[yt[top]], predicted=labels[classes[probabilities[top].argmax(axis=1)]],
                               self_confidence=probabilities[top, encoded[top]])
    save_table(examples, "label_issues_top40")
    path = config.mod_dir() / "lightgbm.joblib"
    base = joblib.load(path)["model"] if path.exists() else _fit("lightgbm", params, X, y)
    keep = np.ones(len(y), dtype=bool)
    keep[indices[flagged]] = False
    refit = _fit("lightgbm", params, X[keep], y[keep]) if len(flagged) else base
    before, after = [macro_f1(m["y_test"], predict_proba(model, m["X_test"]).argmax(axis=1)) for model in (base, refit)]
    save_table(pd.DataFrame([{"flagged_rows_removed": len(flagged), "before_macro_f1": before, "after_macro_f1": after,
                              "macro_f1_change": after - before}]), "label_issues_retraining")
    return f"cleanlab flagged {len(flagged):,}/{len(yt):,} tuning products ({len(flagged) / len(yt):.1%}). Test macro-F1 {before:.4f} → {after:.4f}."


def _incomplete(m, train, test):
    """Plot training class shares by ingredient counts and text availability."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, values, name in zip(axes, [ingredient_count_bins(train["ingredients_n"]),
                                      train["ingredients_text"].notna().map({True: "Present", False: "Missing"})],
                                ["Ingredient count", "Ingredient text"]):
        share = pd.crosstab(values, train["nova_group"], normalize="index").reindex(columns=range(1, 5), fill_value=0)
        bottom = np.zeros(len(share))
        for i, label in enumerate(config.CLASS_NAMES, 1):
            ax.bar(share.index.astype(str), share[i], bottom=bottom, label=label)
            bottom += share[i].to_numpy()
        ax.set(xlabel=name, ylabel="Training class share", ylim=(0, 1))
    axes[1].legend(loc="lower right")
    save_fig(fig, "extra", "nova_by_ingredients_n")
    return f"Ingredient text is present for {train['ingredients_text'].notna().mean():.1%} of training products."


def _calibration(m, train, test):
    """Plot full-model reliability and compare isotonic calibration on untouched test rows."""
    rankings = ranked_full_models(limit=3)
    if not rankings:
        raise ValueError("No full-feature model available to calibrate")
    fig, ax = plt.subplots(figsize=(7, 5))
    y_test = m["y_test"]
    for name in rankings[:3]:
        model = joblib.load(config.mod_dir() / f"{name}.joblib")["model"]
        bins = calibration_bins(y_test, predict_proba(model, m["X_test"]))
        ax.plot(bins["confidence"], bins["accuracy"], "o-", label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set(xlabel="Mean top-label confidence", ylabel="Accuracy in bin", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    save_fig(fig, "extra", "reliability")

    name = rankings[0]
    params = best_params(name)
    y = m["y_train"]
    fit_rows, calibration_rows = group_folds(y, m["groups_train"], 5)[0]
    if name == "gradient_boosting":
        fit_rows = fit_rows[sample_indices(y[fit_rows], config.cfg()["gb_rows"])]
    builder = FeatureBuilder().fit(train.iloc[fit_rows])
    model = _fit(name, params, builder.transform(train.iloc[fit_rows]), y[fit_rows])
    try:
        from sklearn.frozen import FrozenEstimator
    except ImportError:
        calibrated = CalibratedClassifierCV(model, cv="prefit", method="isotonic")
    else:
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    calibrated.fit(builder.transform(train.iloc[calibration_rows]), y[calibration_rows])
    X_test = builder.transform(test)
    rows = []
    for kind, candidate in [("before", model), ("isotonic", calibrated)]:
        proba = predict_proba(candidate, X_test)
        rows.append(dict(model=name, calibration=kind, n_fit=len(fit_rows), n_calibration=len(calibration_rows),
                         ece=expected_calibration_error(y_test, proba), macro_f1=macro_f1(y_test, proba.argmax(axis=1))))
    save_table(pd.DataFrame(rows), "calibration")
    return (f"{name} isotonic calibration on {len(calibration_rows):,} held-out training products changed test ECE "
            f"{rows[0]['ece']:.4f} → {rows[1]['ece']:.4f}, macro-F1 {rows[0]['macro_f1']:.4f} → {rows[1]['macro_f1']:.4f}.")


def _scatter(coords, labels, method, file):
    """Save a two-dimensional map colored by class or category."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for label in pd.unique(labels):
        ax.scatter(*coords[labels == label].T, alpha=.4, s=8, label=label)
    ax.set(xlabel=f"{method} dimension 1", ylabel=f"{method} dimension 2")
    ax.legend(markerscale=2, fontsize=8, loc="best")
    save_fig(fig, "extra", file)


def _maps(m, train, test):
    """Embed held-out nutrition and full features and measure local class overlap."""
    try:
        from umap import UMAP
    except Exception as exc:
        log("extra", f"Warning: UMAP unavailable, using t-SNE: {exc}")
        UMAP = None
    method = "UMAP" if UMAP else "t-SNE"
    umap_options = {"compatibility_layout": True} if UMAP and "compatibility_layout" in signature(UMAP).parameters else {}
    idx = sample_indices(m["y_test"], min(10000, config.cfg()["analysis_rows"]))
    if len(idx) < 5:
        raise ValueError("At least five test products are required for 2D maps")
    y = m["y_test"][idx]
    X = m["X_test"][idx]
    group = np.asarray(m["feature_groups"])
    names = np.asarray(config.CLASS_NAMES)[y]
    rows = []
    for kind, data in [("nutrition", X[:, group == "N"]), ("all", X)]:
        scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(data))
        if kind == "all":
            scaled = TruncatedSVD(n_components=min(50, scaled.shape[1] - 1, len(scaled) - 1),
                                  random_state=config.SEED).fit_transform(scaled)
        if UMAP:
            projector = UMAP(n_neighbors=min(30, len(idx) - 1), min_dist=.1, random_state=config.SEED, n_jobs=1, **umap_options)
        else:
            projector = TSNE(perplexity=min(30, len(idx) - 1), random_state=config.SEED)
        coords = projector.fit_transform(scaled)
        folds = StratifiedKFold(3, shuffle=True, random_state=config.SEED)
        neighbors = min(15, len(y) - int(np.ceil(len(y) / 3)))
        accuracy = cross_val_score(KNeighborsClassifier(n_neighbors=neighbors), coords, y, cv=folds, scoring="accuracy").mean()
        rows.append(dict(features=kind, method=method, n_products=len(idx), knn_cv_accuracy=accuracy))
        _scatter(coords, names, method, f"umap_{kind}")
        if kind == "all":
            pnns = test.iloc[idx]["pnns_groups_1"].fillna("Missing")
            pnns = pnns.where(pnns.isin(pnns.value_counts().head(12).index), "Other")
            _scatter(coords, pnns.to_numpy(), method, "umap_all_by_pnns")
    save_table(pd.DataFrame(rows), "class_overlap")
    return (f"{method} embedding 15-NN CV accuracy: nutrition {rows[0]['knn_cv_accuracy']:.4f}, all {rows[1]['knn_cv_accuracy']:.4f}. "
            "Both maps were fitted on the plotted sample before scoring neighborhood overlap.")


def _learning_curves(m, train, test):
    """Fit each chosen model on five stratified training fractions."""
    y = m["y_train"]
    names = ["decision_tree", "random_forest", "lightgbm"]
    params = {name: best_params(name) for name in names}
    rows = []
    for fraction in (.05, .1, .25, .5, 1.):
        indices = sample_indices(y, max(1, round(len(y) * fraction)))
        X_sub, y_sub = m["X_train"][indices], y[indices]
        for name in names:
            model = _fit(name, params[name], X_sub, y_sub)
            f1 = macro_f1(m["y_test"], predict_proba(model, m["X_test"]).argmax(axis=1))
            rows.append(dict(model=name, fraction=fraction, n_train=len(indices), macro_f1=f1))
    table = pd.DataFrame(rows)
    save_table(table, "learning_curves")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in table.groupby("model"):
        ax.plot(group["n_train"], group["macro_f1"], "o-", label=name)
    ax.set(xscale="log", xlabel="Training products", ylabel="Test macro-F1")
    ax.legend()
    save_fig(fig, "extra", "learning_curves")
    return "Learning-curve test macro-F1 at 5% and 100% of train: " + ", ".join(
        f"{name} {group['macro_f1'].iloc[0]:.4f} → {group['macro_f1'].iloc[-1]:.4f}"
        for name, group in table.groupby("model")) + "."


def _split_ablation(m, train, test):
    """Compare grouped evaluation with a random split of the exact same products."""
    pool = pd.concat([train, test], ignore_index=True).sort_values("code")
    train_random, test_random = train_test_split(pool, test_size=.2, stratify=pool["nova_group"], random_state=config.SEED)
    builder = FeatureBuilder().fit(train_random)
    y_train, y_test = (part["nova_group"].to_numpy(dtype=int) - 1 for part in (train_random, test_random))
    model = _fit("lightgbm", best_params("lightgbm"), builder.transform(train_random), y_train)
    random_f1 = macro_f1(y_test, predict_proba(model, builder.transform(test_random)).argmax(axis=1))
    results = pd.read_csv(config.res_dir() / "results_table.csv").set_index("model")
    group_f1 = results.at["lightgbm", "macro_f1"]
    overlap = len(set(train_random["brand_norm"]) & set(test_random["brand_norm"]))
    save_table(pd.DataFrame([dict(split="brand_grouped", macro_f1=group_f1, n_train=len(train), n_test=len(test), overlapping_brands=0),
                             dict(split="random_stratified", macro_f1=random_f1, n_train=len(train_random),
                                  n_test=len(test_random), overlapping_brands=overlap)]), "split_ablation")
    return (f"LightGBM macro-F1 was {group_f1:.4f} with a brand-grouped split and {random_f1:.4f} with a random split. "
            f"The random split shared {overlap:,} brands across train and test.")


def _cross_country(m, train, test):
    """Fit on French products and compare test products with known primary countries."""
    train_country, test_country = (frame["countries_tags"].str.split(",", n=1).str[0].str.strip() for frame in (train, test))
    french_train = train_country.eq("en:france").fillna(False).to_numpy(dtype=bool)
    if not french_train.any():
        raise ValueError("No training products list France as their first country")
    builder = FeatureBuilder().fit(train.loc[french_train])
    model = _fit("lightgbm", best_params("lightgbm"), builder.transform(train.loc[french_train]), m["y_train"][french_train])
    all_pred = predict_proba(model, builder.transform(test)).argmax(axis=1)
    rows = []
    for name, bucket in [("France", test_country.eq("en:france")), ("Non-France", test_country.notna() & test_country.ne("en:france"))]:
        mask = bucket.fillna(False).to_numpy(dtype=bool)
        true, pred = m["y_test"][mask], all_pred[mask]
        rows.append(dict(test_country=name, n_train=int(french_train.sum()), n_test=int(mask.sum()),
                         macro_f1=macro_f1(true, pred) if mask.any() else np.nan))
    save_table(pd.DataFrame(rows), "cross_country")
    return (f"France-trained LightGBM macro-F1: France {rows[0]['macro_f1']:.4f}, non-France {rows[1]['macro_f1']:.4f}. "
            f"Excluded {test_country.isna().sum():,} test products with missing country from both groups.")


def main(mode: str) -> None:
    """Run independent additional analyses and summarize their outcomes."""
    config.set_mode(mode)
    seed_everything()
    m, train, test = load_matrices(), load_split("train"), load_split("test")
    analyses = {"label quality": _label_quality, "incomplete data": _incomplete, "calibration": _calibration,
                "2D maps": _maps, "learning curves": _learning_curves, "split ablation": _split_ablation, "cross-country": _cross_country}
    lines = []
    for name, function in analyses.items():
        log("extra", f"Running {name}")
        try:
            lines.append(f"- {function(m, train, test)}")
        except Exception as exc:
            message = f"{name} failed: {type(exc).__name__}: {exc}"
            log("extra", message)
            lines.append(f"- {message}")
    write_summary("extra", lines)


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
