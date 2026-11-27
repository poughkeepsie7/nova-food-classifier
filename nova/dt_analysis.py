"""WHAT: Analyze decision-tree depth and cost-complexity pruning.
WHY: Validation curves and exported rules explain tree size and overfitting.
INPUTS: Train matrices and optional best parameters. OUTPUTS: Curves and rules.
RUN: python dt_analysis.py --mode fast
KEY DECISIONS:
- Use grouped validation to select the simplest tree within one standard error.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import config
from features import load_builder, load_training
from metrics import macro_f1
from models import best_params
from split import group_folds
from utils import cli_parser, log, sample_indices, save_fig, save_table, seed_everything, write_summary, write_text
from matplotlib import pyplot as plt


def _tree(**params):
    """Create a seeded class-balanced decision tree."""
    return DecisionTreeClassifier(random_state=config.SEED, class_weight="balanced", **params)


def _prepare(X, y, folds):
    """Precompute fold-local median imputations reused for every tree size."""
    for train, valid in folds:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        yield imputer.fit_transform(X[train]), y[train], imputer.transform(X[valid]), y[valid]


def _scores(folds, **params):
    """Return one train and validation macro-F1 pair per fold."""
    scores = []
    for Xt, yt, Xv, yv in folds:
        tree = _tree(**params).fit(Xt, yt)
        scores.append((macro_f1(yt, tree.predict(Xt)), macro_f1(yv, tree.predict(Xv))))
    return np.asarray(scores)


def _depth_curve(folds):
    """Save the depth validation curve and return its best depth and score."""
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, None]
    values = [_scores(folds, max_depth=depth).mean(axis=0) for depth in depths]
    df = pd.DataFrame(values, columns=["train_macro_f1", "cv_macro_f1"]).assign(depth=[str(d) for d in depths])
    save_table(df[["depth", "train_macro_f1", "cv_macro_f1"]], "dt_depth_curve")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["depth"], df["train_macro_f1"], "o-", label="Train")
    ax.plot(df["depth"], df["cv_macro_f1"], "o-", label="Group CV")
    ax.set(xlabel="Maximum depth", ylabel="Macro-F1")
    ax.legend()
    save_fig(fig, "dt", "depth_curve")
    return df.loc[df["cv_macro_f1"].idxmax()]


def _pruning(X, y, folds):
    """Evaluate a pruning path and pick the largest alpha within one CV standard error."""
    train, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=config.SEED)
    Xt, yt, Xv, yv = next(_prepare(X, y, [(train, val)]))
    path = _tree().cost_complexity_pruning_path(Xt, yt).ccp_alphas
    quantiles = np.minimum(len(path) - 1, np.linspace(0, len(path) - 1, 30).round().astype(int))
    rows = []
    for alpha in np.unique(np.maximum(0, path[quantiles])):
        tree = _tree(ccp_alpha=alpha).fit(Xt, yt)
        rows.append(dict(ccp_alpha=alpha, train_macro_f1=macro_f1(yt, tree.predict(Xt)),
                         validation_macro_f1=macro_f1(yv, tree.predict(Xv)), leaves=tree.get_n_leaves(), depth=tree.get_depth()))
    df = pd.DataFrame(rows).assign(cv_macro_f1=np.nan, cv_se=np.nan)
    for index in df.sort_values(["validation_macro_f1", "ccp_alpha"], ascending=False).head(5).index:
        scores = _scores(folds, ccp_alpha=df.at[index, "ccp_alpha"])[:, 1]
        df.loc[index, ["cv_macro_f1", "cv_se"]] = scores.mean(), scores.std(ddof=1) / np.sqrt(len(scores))
    best = df.loc[df["cv_macro_f1"].idxmax()]
    chosen = df.loc[df.loc[df["cv_macro_f1"] >= best["cv_macro_f1"] - best["cv_se"], "ccp_alpha"].idxmax()]
    df["chosen"] = df.index == chosen.name
    save_table(df, "dt_ccp")
    fig, (score_ax, leaves_ax) = plt.subplots(1, 2, figsize=(10, 4))
    score_ax.plot(df["ccp_alpha"], df["train_macro_f1"], "o-", label="Train")
    score_ax.plot(df["ccp_alpha"], df["validation_macro_f1"], "o-", label="Validation")
    leaves_ax.plot(df["ccp_alpha"], df["leaves"], "o-")
    for ax, label in [(score_ax, "Macro-F1"), (leaves_ax, "Leaves")]:
        ax.axvline(chosen["ccp_alpha"], color="grey", ls="--")
        ax.set(xscale="symlog", xlabel="Pruning alpha", ylabel=label)
        ax.set_xscale("symlog", linthresh=max(1e-12, float(path[quantiles][path[quantiles] > 0].min(initial=1e-5)) / 2))
    score_ax.legend()
    save_fig(fig, "dt", "ccp_alpha")
    return chosen


def main(mode: str) -> None:
    """Run depth and pruning diagnostics and export interpretable tree rules."""
    config.set_mode(mode)
    seed_everything()
    m = load_training()
    X, y, groups = m["X_train"], m["y_train"], m["groups_train"]
    sample = sample_indices(y, config.cfg()["tune_rows"])
    idx = group_folds(y[sample], groups[sample], config.cfg()["cv_folds"])
    folds = list(_prepare(X[sample], y[sample], idx))
    best = _depth_curve(folds)
    chosen = _pruning(X[sample], y[sample], folds)
    names = load_builder().feature_names_
    tree = _tree(max_depth=3).fit(SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X), y)
    fig, ax = plt.subplots(figsize=(19, 8))
    plot_tree(tree, feature_names=names, class_names=[config.CLASS_NAMES[i] for i in tree.classes_],
              filled=True, rounded=True, ax=ax, fontsize=8)
    save_fig(fig, "dt", "tree_depth3")
    write_text(config.res_dir() / "dt_rules_depth3.txt", export_text(tree, feature_names=names))
    write_summary("dt", [f"- Depth {best['depth']} peaks at CV macro-F1 {best['cv_macro_f1']:.4f}.",
                         f"- One-standard-error alpha: {chosen['ccp_alpha']:.7g}, with {int(chosen['leaves'])} leaves in the pruning split.",
                         f"- Optuna decision tree parameters (defaults if untuned): `{best_params('decision_tree')}`."])
    log("dt", "Saved depth, pruning and depth-three rules")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
