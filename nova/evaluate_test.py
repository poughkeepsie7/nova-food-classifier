"""WHAT: Evaluate every trained classifier on the shared held-out split.
WHY: A single held-out protocol makes models comparable across feature sets.
INPUTS: Test matrices, test text and model bundles. OUTPUTS: Tables and figures.
RUN: python evaluate_test.py --mode fast
KEY DECISIONS:
- Use identical resamples for the paired bootstrap of the two leading models.
"""

import joblib
import numpy as np
import pandas as pd

import config
from features import load_matrices
from metrics import evaluate, macro_f1, plot_confusion, plot_roc
from models import predict_proba
from split import load_split
from utils import Timer, cli_parser, log, save_fig, save_table, seed_everything, write_summary
from matplotlib import pyplot as plt


def ranked_full_models(allowed=None, limit=None) -> list[str]:
    """Read held-out rankings and return eligible full-feature classifiers in order."""
    results = pd.read_csv(config.res_dir() / "results_table.csv").sort_values("macro_f1", kind="stable", ascending=False)
    names = []
    for name in results["model"]:
        if allowed is not None and name not in allowed:
            continue
        path = config.mod_dir() / f"{name}.joblib"
        if path.exists() and joblib.load(path)["feature_set"] == "FULL":
            names.append(name)
            if len(names) == limit:
                break
    return names


def _paired(y, first, second):
    """Estimate the mean macro-F1 difference and probability of a positive difference."""
    rng = np.random.default_rng(config.SEED)
    differences = []
    for _ in range(1000):
        indices = rng.integers(len(y), size=len(y))
        differences.append(macro_f1(y[indices], first[indices]) - macro_f1(y[indices], second[indices]))
    delta = np.asarray(differences)
    return delta.mean(), (delta > 0).mean()


def _plots(results):
    """Save the F1–latency trade-off and the model score comparison."""
    fig, ax = plt.subplots(figsize=(11, 6))
    ordered_speed = results.sort_values(["infer_ms_per_1k", "macro_f1"], ascending=[True, False])
    frontier = ordered_speed.loc[ordered_speed["macro_f1"] > ordered_speed["macro_f1"].cummax().shift(fill_value=-np.inf)]
    ax.step(frontier["infer_ms_per_1k"], frontier["macro_f1"], where="post", color="grey", ls="--", lw=1, label="Pareto frontier")
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for i, row in enumerate(results.itertuples()):
        ax.scatter(row.infer_ms_per_1k, row.macro_f1, marker=markers[i % len(markers)],
                   color=plt.get_cmap("tab20")(i % 20), label=row.model, zorder=3)
    ax.set(xscale="log", xlabel="Inference milliseconds per 1,000 products", ylabel="Test macro-F1")
    ax.margins(x=.12, y=.12)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
    save_fig(fig, "results", "pareto")
    ordered = results.iloc[::-1]
    error = np.maximum(0, np.vstack([ordered["macro_f1"] - ordered["macro_f1_ci_low"],
                                     ordered["macro_f1_ci_high"] - ordered["macro_f1"]]))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ordered["model"], ordered["macro_f1"], xerr=error, capsize=3)
    ax.set(xlabel="Test macro-F1 with 95% bootstrap CI", xlim=(0, 1))
    save_fig(fig, "results", "macro_f1_bars")


def main(mode: str) -> None:
    """Score all bundles and publish component metrics and overall rankings."""
    config.set_mode(mode)
    seed_everything()
    matrices = load_matrices()
    X, y = matrices["X_test"], matrices["y_test"]
    paths = sorted(path for path in config.mod_dir().glob("*.joblib")
                   if not path.name.startswith(".") and path.name != "feature_builder.joblib")
    if not paths:
        raise ValueError("No trained models found. Run tune_train and pca first.")
    rows, class_rows, predictions = [], [], {}
    text_test = None
    for path in paths:
        bundle = joblib.load(path)
        name, model = bundle["name"], bundle["model"]
        if bundle["feature_set"] == "TEXT":
            if text_test is None:
                text_test = load_split("test")
            inputs = bundle["text_featurizer"].transform(text_test)
        else:
            inputs = X
        times = []
        for _ in range(3):
            with Timer() as timing:
                proba = predict_proba(model, inputs)
            times.append(timing.elapsed)
        pred = proba.argmax(axis=1)
        predictions[name] = pred
        row = evaluate(name, y, pred, proba, bundle["train_time_s"], np.median(times))
        rows.append(row)
        for i, label in enumerate(config.CLASS_NAMES, 1):
            class_rows.append({"model": name, "class": label, "precision": row[f"precision_{i}"],
                               "recall": row[f"recall_{i}"], "f1": row[f"f1_{i}"], "support": int((y == i - 1).sum())})
        plot_confusion(y, pred, name)
        plot_roc(y, proba, name)
        log("evaluate", f"{name} macro-F1 {row['macro_f1']:.4f}")
    table = pd.DataFrame(rows).sort_values("macro_f1", kind="stable", ascending=False)
    best = table.iloc[0]
    lines = [f"- {best.model}: macro-F1 {best.macro_f1:.4f} (95% CI {best.macro_f1_ci_low:.4f}–{best.macro_f1_ci_high:.4f}), "
             f"accuracy {best.accuracy:.4f}, QWK {best.qwk:.4f}."]
    majority = table.loc[table["model"] == "majority", "macro_f1"]
    if len(majority):
        lines.append(f"- Majority baseline macro-F1 {majority.iloc[0]:.4f}.")
    if len(table) >= 2:
        second = table.iloc[1].model
        mean, wins = _paired(y, predictions[best.model], predictions[second])
        lines.append(f"- Paired bootstrap against {second}: mean macro-F1 difference {mean:+.4f}, leading model wins {wins:.1%} of resamples.")
    _plots(table)
    save_table(pd.DataFrame(class_rows), "per_class_metrics")
    write_summary("evaluate", lines)
    save_table(table, "results_table", markdown=True)


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
