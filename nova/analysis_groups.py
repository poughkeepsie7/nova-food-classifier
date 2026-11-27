"""WHAT: Measure NOVA recoverability by information group.
WHY: Group ablations identify which package information recovers OFF labels.
INPUTS: Matrices, trained LGBM parameters and test results. OUTPUTS: Ablation and Shapley analyses.
RUN: python analysis_groups.py --mode fast
KEY DECISIONS:
- Deduplicate group combinations shared by multiple ablation sequences.
- Use the same tuning subsample for all 32 Shapley coalitions.
"""

from itertools import combinations
from math import factorial

import joblib
import numpy as np
import pandas as pd

import config
from features import load_builder, load_matrices
from metrics import evaluate, lrr, macro_f1
from models import best_params, build_model, fit_model, predict_proba
from split import load_split
from utils import cli_parser, log, sample_indices, save_fig, save_table, seed_everything, write_summary
from matplotlib import pyplot as plt

NAMES = {"N": "Nutrition", "A": "Additives", "I": "Ingredients", "C": "Category", "M": "Metadata"}
ORDERS = ("NCAIM", "IACNM")


def _subsets():
    """Return the unique single, cumulative and leave-one-out subsets."""
    groups = config.GROUPS
    series = [frozenset([g]) for g in groups]
    series.extend(frozenset(order[:i]) for order in ORDERS for i in range(2, 6))
    series.extend(frozenset(groups) - {g} for g in groups)
    return list(dict.fromkeys(series))


def _label(subset):
    """Label a subset in the canonical feature-group order."""
    return "+".join(group for group in config.GROUPS if group in subset)


def _proba(matrices, mask, indices, params):
    """Fit LightGBM on selected rows and columns and score the held-out rows."""
    Xt, y, Xv = matrices["X_train"], matrices["y_train"], matrices["X_test"]
    # np.ix_ avoids copying all columns for each training coalition.
    cols = np.flatnonzero(mask)
    model = fit_model(build_model("lightgbm", params), Xt[np.ix_(indices, cols)], y[indices], params["balanced"])
    return predict_proba(model, Xv[:, cols])


def _shapley(matrices, builder, majority_f1):
    """Fit all coalitions and return exact group contributions for their value function."""
    groups = config.GROUPS
    params = dict(best_params("lightgbm"), n_estimators=200)
    sample = sample_indices(matrices["y_train"], config.cfg()["tune_rows"])
    y = matrices["y_test"]
    values = {frozenset(): majority_f1}
    for size in range(1, len(groups) + 1):
        for subset in combinations(groups, size):
            proba = _proba(matrices, builder.group_mask(subset), sample, params)
            values[frozenset(subset)] = macro_f1(y, proba.argmax(axis=1))
    rows = []
    for group in groups:
        value = 0.
        for subset, base in values.items():
            if group not in subset:
                weight = factorial(len(subset)) * factorial(len(groups) - len(subset) - 1) / factorial(len(groups))
                value += weight * (values[subset | {group}] - base)
        rows.append((group, NAMES[group], value))
    table = pd.DataFrame(rows, columns=["group", "information", "shapley_value"])
    expected = values[frozenset(groups)] - majority_f1
    actual = table["shapley_value"].sum()
    if not np.isclose(actual, expected):
        raise RuntimeError("Group Shapley efficiency check failed")
    log("groups", f"Exact Shapley sum {actual:.6f}, full minus empty {expected:.6f}")
    return table, expected


def _plots(table, shapley, majority):
    """Draw uncertainty, cumulative, leave-one-out, class and attribution figures."""
    indexed = table.set_index("subset")
    single = indexed.loc[config.GROUPS]
    interval = np.maximum(0, np.vstack([single["macro_f1"] - single["macro_f1_ci_low"],
                                        single["macro_f1_ci_high"] - single["macro_f1"]]))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([NAMES[group] for group in config.GROUPS], single["macro_f1"], yerr=interval, capsize=3)
    ax.axhline(majority, color="grey", ls="--", label="Majority")
    ax.set(ylabel="Test macro-F1", ylim=(0, 1))
    ax.legend()
    save_fig(fig, "groups", "single_groups")

    fig, ax = plt.subplots(figsize=(8, 4))
    for order in ORDERS:
        sequence = [_label(frozenset(order[:i])) for i in range(1, 6)]
        ax.plot(range(1, 6), indexed.loc[sequence, "macro_f1"], "o-", label=" → ".join(order))
    ax.set(xlabel="Number of information groups", ylabel="Test macro-F1", xticks=range(1, 6))
    ax.legend()
    save_fig(fig, "groups", "cumulative")

    missing = [_label(frozenset(config.GROUPS) - {group}) for group in config.GROUPS]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([NAMES[g] for g in config.GROUPS], indexed.loc[missing, "marginal_drop"])
    ax.axhline(0, color="black", lw=.7)
    ax.set(ylabel="Macro-F1 drop when omitted")
    save_fig(fig, "groups", "leave_one_out")

    fig, ax = plt.subplots(figsize=(6, 7))
    im = ax.imshow(table[[f"f1_{i}" for i in range(1, 5)]].to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=range(4), xticklabels=config.CLASS_NAMES, yticks=range(len(table)), yticklabels=table["subset"])
    fig.colorbar(im, ax=ax, label="Class F1")
    save_fig(fig, "groups", "per_class_heatmap")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(shapley["information"], shapley["shapley_value"])
    ax.axhline(0, color="black", lw=.7)
    ax.set(ylabel="Shapley contribution to macro-F1")
    save_fig(fig, "groups", "shapley")


def main(mode: str) -> None:
    """Fit and score group subsets, then save exact group Shapley results."""
    config.set_mode(mode)
    seed_everything()
    builder, matrices = load_builder(), load_matrices()
    train_y, test_y = matrices["y_train"], matrices["y_test"]
    majority_class = np.bincount(train_y, minlength=4).argmax()
    majority = macro_f1(test_y, np.full(len(test_y), majority_class))
    rows = []
    params = best_params("lightgbm")
    for subset in _subsets():
        label = _label(subset)
        log("groups", f"LightGBM ablation {label}")
        proba = _proba(matrices, builder.group_mask(subset), np.arange(len(train_y)), params)
        rows.append(evaluate(label, test_y, proba.argmax(axis=1), proba, n_boot=200))
    text_path = config.mod_dir() / "tfidf_logreg.joblib"
    if text_path.exists():
        bundle = joblib.load(text_path)
        proba = predict_proba(bundle["model"], bundle["text_featurizer"].transform(load_split("test")))
        rows.append(evaluate("TEXT", test_y, proba.argmax(axis=1), proba, n_boot=200))
    cols = ["model", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", *[f"f1_{i}" for i in range(1, 5)], "recall_4", "qwk"]
    table = pd.DataFrame(rows)[cols].rename(columns={"model": "subset"})
    full = table.loc[table["subset"] == _label(config.GROUPS), "macro_f1"].iloc[0]
    table["lrr"] = table["macro_f1"].map(lambda f1: lrr(f1, full, majority))
    table["removed_group"] = table["subset"].map({ _label(set(config.GROUPS) - {g}): g for g in config.GROUPS })
    table["marginal_drop"] = (full - table["macro_f1"]).where(table["removed_group"].notna())
    save_table(table, "group_ablation")
    log("groups", "Fitting the 32 group-Shapley coalitions including the majority baseline")
    shapley, gain = _shapley(matrices, builder, majority)
    save_table(shapley, "group_shapley")
    _plots(table, shapley, majority)
    singles = table.set_index("subset").loc[config.GROUPS]
    lines = [f"- {NAMES[group]} alone: macro-F1 {row.macro_f1:.4f}, LRR {row.lrr:.3f}." for group, row in singles.iterrows()]
    lines.append(f"- All groups: macro-F1 {full:.4f}, against majority {majority:.4f}.")
    lines.append(f"- Shapley values sum to {gain:.4f} on the shared tuning subsample.")
    write_summary("groups", lines)


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
