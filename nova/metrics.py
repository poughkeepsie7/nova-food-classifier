"""WHAT: Compute four-class evaluation, calibration and uncertainty metrics.
WHY: Different mistakes and changes in class balance matter beyond accuracy.
INPUTS: Labels, predictions and probabilities. OUTPUTS: Metrics and figures.
RUN: Import from an evaluation or analysis script.
KEY DECISIONS:
- Use the same four class labels across models, even when a class is absent.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

import config
from utils import save_fig, save_table
from matplotlib import pyplot as plt

LABELS = np.arange(len(config.CLASS_NAMES))


def macro_f1(y_true, y_pred) -> float:
    """Compute class-balanced F1 from an efficient four-by-four count table."""
    true, pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    counts = np.bincount(4 * true + pred, minlength=16).reshape(4, 4)
    total = counts.sum(axis=0) + counts.sum(axis=1)
    return float(np.divide(2 * counts.diagonal(), total, out=np.zeros(4), where=total != 0).mean())


def expected_calibration_error(y_true, y_proba, n_bins: int = 15) -> float:
    """Return the weighted gap between top-label confidence and accuracy."""
    bins = calibration_bins(y_true, y_proba, n_bins)
    return float(np.average(np.abs(bins["accuracy"] - bins["confidence"]), weights=bins["count"])) if len(bins) else np.nan


def calibration_bins(y_true, y_proba, n_bins: int = 15) -> pd.DataFrame:
    """Return populated equal-width confidence bins with mean accuracy and confidence."""
    proba = np.asarray(y_proba)
    confidence = proba.max(axis=1)
    ids = np.clip((confidence * n_bins).astype(int), 0, n_bins - 1)
    return (pd.DataFrame({"bin": ids, "accuracy": proba.argmax(axis=1) == np.asarray(y_true), "confidence": confidence})
            .groupby("bin").agg(count=("accuracy", "size"), accuracy=("accuracy", "mean"), confidence=("confidence", "mean")))


def ordinal_scores(y_true, y_pred) -> dict:
    """Return quadratic weighted kappa and two ordered error rates."""
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    error = np.abs(true - pred)
    qwk = cohen_kappa_score(true, pred, labels=LABELS, weights="quadratic") if len(np.unique([true, pred])) > 1 else np.nan
    return {"qwk": qwk, "ordinal_mae": error.mean(), "severe_error_rate": (error >= 2).mean()}


def recall_at_precision(y_true, y_proba, cls: int = 3, min_precision: float = .95) -> float:
    """Return maximum class recall at or above the requested precision."""
    positive = np.asarray(y_true) == cls
    if not positive.any():
        return 0.0
    precision, recall, _ = precision_recall_curve(positive, y_proba[:, cls])
    return float(recall[precision >= min_precision].max(initial=0))


def evaluate(name: str, y_true, y_pred, y_proba, train_time_s: float = np.nan,
             infer_time_s: float = np.nan, n_boot: int = 1000) -> dict:
    """Compute the flat NOVA result row and a reproducible bootstrap interval."""
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    proba = np.asarray(y_proba)
    if not len(true):
        raise ValueError("Evaluation requires at least one labelled row")
    precision, recall, f1, support = precision_recall_fscore_support(true, pred, labels=LABELS, zero_division=0)
    rng = np.random.default_rng(config.SEED)
    boot = []
    for _ in range(n_boot):
        indices = rng.integers(len(true), size=len(true))
        boot.append(macro_f1(true[indices], pred[indices]))
    low, high = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    row = dict(model=name, accuracy=accuracy_score(true, pred), macro_f1=f1.mean(),
               macro_f1_ci_low=low, macro_f1_ci_high=high, weighted_f1=np.average(f1, weights=support))
    for key, scores in (("precision", precision), ("recall", recall), ("f1", f1)):
        row.update({f"{key}_{i + 1}": scores[i] for i in LABELS})
    auc = []
    for i in LABELS:
        target = true == i
        try:
            auc.append(roc_auc_score(target, proba[:, i]) if target.any() and not target.all() else np.nan)
        except ValueError:
            auc.append(np.nan)
    row["roc_auc_ovr_macro"] = np.nanmean(auc) if np.isfinite(auc).any() else np.nan
    row.update({f"roc_auc_{i + 1}": auc[i] for i in LABELS})
    row.update(ordinal_scores(true, pred), ece=expected_calibration_error(true, proba),
               nova4_recall_at_p95=recall_at_precision(true, proba), train_time_s=train_time_s,
               infer_time_s=infer_time_s, infer_ms_per_1k=infer_time_s / len(true) * 1_000_000)
    return row


def plot_confusion(y_true, y_pred, name: str) -> None:
    """Save raw and row-normalized confusion matrices and the raw count table."""
    counts = confusion_matrix(y_true, y_pred, labels=LABELS)
    totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals != 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, title, fmt in zip(axes, [counts, normalized], ["Counts", "Share of true class"], ["d", ".0%"]):
        ax.imshow(values, cmap="Blues", vmin=0, vmax=values.max() or 1)
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, format(values[i, j], fmt), ha="center", va="center",
                    color="white" if values[i, j] > .6 * values.max() else "black")
        ax.set(xticks=LABELS, yticks=LABELS, xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
               title=title, xlabel="Predicted", ylabel="True label")
    fig.suptitle(name)
    fig.tight_layout()
    save_fig(fig, "confusion", name)
    save_table(pd.DataFrame(counts, columns=config.CLASS_NAMES).assign(true_label=config.CLASS_NAMES), f"confusion_{name}")


def plot_roc(y_true, y_proba, name: str) -> None:
    """Save a one-versus-rest ROC plot for the classes with usable labels."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, label in enumerate(config.CLASS_NAMES):
        target = np.asarray(y_true) == i
        if target.any() and not target.all():
            fpr, tpr, _ = roc_curve(target, y_proba[:, i])
            ax.plot(fpr, tpr, label=f"{label} ({roc_auc_score(target, y_proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set(title=name, xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(loc="lower right")
    save_fig(fig, "roc", name)


def lrr(score_subset: float, score_full: float, score_baseline: float) -> float:
    """Measure the share of improvement over baseline recovered by a subset."""
    denominator = score_full - score_baseline
    return (score_subset - score_baseline) / denominator if denominator else np.nan
