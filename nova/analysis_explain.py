"""WHAT: Explain tree predictions and measure where classification errors occur.
WHY: Feature attributions and subgroup errors reveal different model behavior.
INPUTS: Ranked models and test data. OUTPUTS: SHAP, permutation and error artifacts.
RUN: python analysis_explain.py --mode fast
KEY DECISIONS:
- Preserve full model inputs when permuting only the top-ranked features.
- Report error analysis even when TreeSHAP is unavailable.
"""

from inspect import signature

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

import config
from evaluate_test import ranked_full_models
from features import load_builder, load_matrices
from metrics import macro_f1
from models import best_params, build_model, fit_model, predict_proba
from split import load_split
from utils import cli_parser, ingredient_count_bins, log, sample_indices, save_fig, save_table, seed_everything, write_summary
from matplotlib import pyplot as plt

TREE_NAMES = ["lightgbm", "xgboost", "catboost", "hist_gradient_boosting", "random_forest"]


def _shap_values(shap, model, X):
    """Return four aligned SHAP channels and the matrix seen by the tree."""
    if isinstance(model, Pipeline):
        X, model = model[:-1].transform(X), model.steps[-1][1]
    raw = shap.TreeExplainer(model).shap_values(X)
    classes = np.asarray(getattr(model, "_nova_classes", model.classes_), dtype=int).ravel()
    if isinstance(raw, list):
        values = np.stack(raw, axis=-1)
    else:
        values = np.asarray(raw)
        if values.shape != (*X.shape, len(classes)) and values.shape == (len(classes), *X.shape):
            values = values.transpose(1, 2, 0)
        if values.ndim == 2 and len(classes) == 2:
            values = np.stack([-values, values], axis=-1)
    if values.shape != (*X.shape, len(classes)):
        raise ValueError(f"Unsupported SHAP shape {values.shape} for {X.shape} and classes {classes}")
    aligned = np.zeros((*X.shape, 4), dtype=values.dtype)
    aligned[:, :, classes] = values
    return aligned, X


def _beeswarm(shap, values, X, names, title, file):
    """Save a SHAP beeswarm with an explicit class and input description."""
    options = {"rng": np.random.default_rng(config.SEED)} if "rng" in signature(shap.summary_plot).parameters else {}
    shap.summary_plot(values, X, feature_names=list(names), show=False, **options)
    fig = plt.gcf()
    fig.suptitle(title)
    save_fig(fig, "shap", file)


def _shap_artifacts(shap, values, X, names, groups):
    """Write per-feature and per-group SHAP tables and plots."""
    importance = np.abs(values).mean(axis=0)
    keys = [f"mean_abs_shap_{i}" for i in range(1, 5)]
    table = pd.DataFrame(importance, columns=keys).assign(feature=names, group=groups)
    save_table(table[["feature", "group", *keys]], "shap_importance")
    by_group = table.groupby("group")[keys].sum().reindex(config.GROUPS)
    save_table(by_group.reset_index(), "shap_by_group")
    top_classes = [np.argsort(importance[:, i])[-20:] for i in range(4)]
    fig, axes = plt.subplots(2, 2, figsize=(17, 14))
    for i, (indices, ax) in enumerate(zip(top_classes, axes.flat)):
        ax.barh(names[indices], importance[indices, i], color=f"C{i}")
        ax.set(title=config.CLASS_NAMES[i], xlabel="Mean absolute SHAP value")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save_fig(fig, "shap", "global_importance")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, key in enumerate(keys):
        ax.bar(by_group.index, by_group[key], bottom=by_group[keys[:i]].sum(axis=1), label=config.CLASS_NAMES[i])
    ax.set(xlabel="Information group", ylabel="Sum of mean absolute SHAP values")
    ax.legend()
    save_fig(fig, "shap", "group_importance")
    for cls in (3, 1):
        _beeswarm(shap, values[:, :, cls], X, names, config.CLASS_NAMES[cls], f"beeswarm_nova{cls + 1}")
    for i, col in enumerate(top_classes[3][-3:][::-1], 1):
        fig, ax = plt.subplots()
        ax.scatter(X[:, col], values[:, col, 3], s=8, alpha=.4)
        ax.set(xlabel=names[col], ylabel="SHAP value for NOVA 4")
        save_fig(fig, "shap", f"dependence_{i}")
    return importance


class _PermutationView:
    """Present a subset of mutable columns for an already fitted full model."""

    def __init__(self, model, X, columns):
        """Keep the original test snapshot and the columns exposed to permutation."""
        self.model, self.X, self.columns = model, X, columns

    def fit(self, X, y):
        """Expose sklearn's estimator interface without refitting the model."""
        return self

    def predict(self, selected):
        """Replace permuted columns and predict with every original feature."""
        X = self.X.copy()
        X[:, self.columns] = selected
        return predict_proba(self.model, X).argmax(axis=1)


def _permutation(model, X, y, importance, names):
    """Permute the 30 leading SHAP features and compare their importance rankings."""
    mean_shap = importance.mean(axis=1)
    top = np.argsort(mean_shap)[-30:][::-1]
    view = _PermutationView(model, X, top)

    def score(estimator, selected, labels):
        """Score permutations with fixed-label macro-F1."""
        return macro_f1(labels, estimator.predict(selected))

    result = permutation_importance(view, X[:, top], y, scoring=score, n_repeats=3, random_state=config.SEED)
    table = pd.DataFrame(dict(feature=names[top], mean_abs_shap=mean_shap[top],
                              importance_mean=result.importances_mean, importance_std=result.importances_std))
    save_table(table.sort_values("importance_mean", ascending=False), "permutation_importance")
    if table["importance_mean"].nunique() < 2 or table["mean_abs_shap"].nunique() < 2:
        return np.nan
    return spearmanr(table["mean_abs_shap"], table["importance_mean"]).statistic


def _explain(ranking, m, builder):
    """Generate SHAP and permutation outputs when a compatible explainer exists."""
    try:
        import shap
    except Exception as exc:
        log("explain", f"Warning: skipping SHAP analyses because SHAP could not load: {exc}")
        return [f"- SHAP unavailable: {exc}."]
    indices = sample_indices(m["y_test"], min(config.cfg()["analysis_rows"], 3000))
    X, y = m["X_test"][indices], m["y_test"][indices]
    names, groups = np.array(builder.feature_names_), np.array(builder.feature_groups_)
    lines = []
    for name in ranking:
        model = joblib.load(config.mod_dir() / f"{name}.joblib")["model"]
        try:
            log("explain", f"Computing TreeSHAP for {name} on {len(indices):,} products")
            values, transformed = _shap_values(shap, model, X)
        except Exception as exc:
            log("explain", f"Warning: TreeSHAP unavailable for {name}: {exc}")
            lines.append(f"- TreeSHAP unavailable for {name}: {exc}.")
            continue
        importance = _shap_artifacts(shap, values, transformed, names, groups)
        rho = _permutation(model, X, y, importance, names)
        lines.append(f"- SHAP model {name}, with Spearman correlation {rho:.3f} between SHAP and permutation scores on the top 30 features.")
        break
    mask = builder.group_mask(["N"])
    params = best_params("lightgbm")
    model = fit_model(build_model("lightgbm", params), m["X_train"][:, mask], m["y_train"], params["balanced"])
    try:
        values, nutrition = _shap_values(shap, model, X[:, mask])
    except Exception as exc:
        log("explain", f"Warning: nutrition-only TreeSHAP unavailable: {exc}")
        lines.append(f"- Nutrition-only SHAP unavailable: {exc}.")
    else:
        _beeswarm(shap, values[:, :, 3], nutrition, names[mask], "NOVA 4 using nutrition only", "beeswarm_nutrition_only_nova4")
    return lines


def _errors_by(factor, values, wrong):
    """Write subgroup error rates and nonparametric bootstrap intervals for binary errors."""
    groups = pd.DataFrame({"value": values.astype("string").fillna("Missing"), "wrong": wrong})
    table = groups.groupby("value")["wrong"].agg(n="size", errors="sum", error_rate="mean").reset_index()
    rng = np.random.default_rng(config.SEED)
    # Resampling binary observations with replacement gives a binomial count.
    bounds = [np.percentile(rng.binomial(n, p, size=1000) / n, [2.5, 97.5])
              for n, p in zip(table["n"], table["error_rate"])]
    table[["ci_low", "ci_high"]] = np.asarray(bounds)
    if isinstance(values.dtype, pd.CategoricalDtype):
        table["value"] = pd.Categorical(table["value"], categories=values.cat.categories.astype(str), ordered=True)
        table = table.sort_values("value")
    else:
        table = table.sort_values("n", ascending=False)
    save_table(table, f"errors_by_{factor}")
    err = np.maximum(0, np.vstack([table["error_rate"] - table["ci_low"], table["ci_high"] - table["error_rate"]]))
    fig, ax = plt.subplots(figsize=(8, max(4, .3 * len(table))))
    ax.barh(table["value"].astype(str), table["error_rate"], xerr=err, capsize=2)
    ax.invert_yaxis()
    ax.set(title=f"Error rate by {factor.replace('_', ' ')}", xlabel="Test error rate with 95% bootstrap CI", xlim=(0, 1.02))
    save_fig(fig, "errors", f"errors_by_{factor}")


def _error_analysis(name, m, test):
    """Profile errors by product attributes, confusion pairs and confidence."""
    model = joblib.load(config.mod_dir() / f"{name}.joblib")["model"]
    proba = predict_proba(model, m["X_test"])
    y, pred = m["y_test"], proba.argmax(axis=1)
    wrong = y != pred
    country = test["countries_tags"].str.split(",").str[0].str.strip().fillna("Missing")
    top = country[country != "Missing"].value_counts().head(8).index
    country = country.where(country.isin([*top, "Missing"]), "Other")
    completeness = pd.qcut(test["completeness"], 10, duplicates="drop") if test["completeness"].nunique() > 1 else test["completeness"]
    factors = {"pnns_groups_1": test["pnns_groups_1"], "country": country, "completeness": completeness,
               "has_ingredients_text": test["ingredients_text"].notna().map({True: "Yes", False: "No"}),
               "ingredients_n": ingredient_count_bins(test["ingredients_n"])}
    for factor, values in factors.items():
        _errors_by(factor, values, wrong)
    confusion = confusion_matrix(y, pred, labels=np.arange(4))
    pairs = [(config.CLASS_NAMES[i], config.CLASS_NAMES[j], confusion[i, j]) for i, j in np.ndindex(confusion.shape) if i != j]
    table = pd.DataFrame(pairs, columns=["true", "predicted", "errors"]).sort_values("errors", ascending=False)
    save_table(table, "confused_class_pairs")
    products = test.loc[wrong, ["code", "product_name", "pnns_groups_1", "ingredients_text", "ingredients_n", "additives_tags"]].copy()
    products["ingredients_text"] = products["ingredients_text"].str.slice(0, 200)
    labels = np.array(config.CLASS_NAMES)
    products = products.assign(true=labels[y[wrong]], predicted=labels[pred[wrong]], confidence=proba.max(axis=1)[wrong])
    save_table(products.nlargest(20, "confidence"), "confident_errors")
    first = table.iloc[0]
    return f"- {name} test error rate {wrong.mean():.1%}. Top directional confusion: {first['true']} → {first.predicted} ({first.errors:,})."


def main(mode: str) -> None:
    """Run tree explanations and independent held-out error diagnostics."""
    config.set_mode(mode)
    seed_everything()
    m, builder = load_matrices(), load_builder()
    ranking = ranked_full_models(TREE_NAMES)
    if not ranking:
        raise ValueError("No compatible tree bundles appear in results_table.csv")
    lines = [_error_analysis(ranking[0], m, load_split("test"))]
    lines.extend(_explain(ranking, m, builder))
    write_summary("explain", lines)
    log("explain", f"Saved error diagnostics for {ranking[0]}")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
