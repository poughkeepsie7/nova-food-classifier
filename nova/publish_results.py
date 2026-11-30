"""Publish the full benchmark and compare saved models without fitting them again."""

import shutil

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

import config
from metrics import LABELS
from models import predict_proba
from split import load_split
from utils import ingredient_count_bins


SUBMISSION = config.ROOT.parent / "submission"
RESULTS = SUBMISSION / "full"
PRIVATE_OUTPUTS = {"confident_errors.csv", "disagreements_sample.csv", "label_issues_top40.csv"}


def collect(results, test, tabular):
    """Replay each bundle on the same rows and check the original confusion counts."""
    y = test["nova_group"].to_numpy() - 1
    countries = test["countries_tags"].str.split(",").str[0].str.strip().fillna("Unknown")
    common = countries[countries != "Unknown"].value_counts().head(8).index
    slices = {
        "ingredient_text": test["ingredients_text"].fillna("").str.strip().ne("").map({True: "Present", False: "Missing"}),
        "ingredient_count": ingredient_count_bins(test["ingredients_n"]).astype("string"),
        "primary_country": countries.where(countries.isin([*common, "Unknown"]), "Other"),
    }
    efficiency, summaries, errors = [], [], []
    for row in results.itertuples(index=False):
        path = config.mod_dir() / f"{row.model}.joblib"
        bundle = joblib.load(path)
        inputs = bundle["text_featurizer"].transform(test) if bundle["feature_set"] == "TEXT" else tabular
        predicted = predict_proba(bundle["model"], inputs).argmax(axis=1)
        wrong = predicted != y
        counts = confusion_matrix(y, predicted, labels=LABELS)
        expected = pd.read_csv(config.res_dir() / f"confusion_{row.model}.csv")[config.CLASS_NAMES].to_numpy()
        if not np.array_equal(counts, expected):
            raise ValueError(f"Replayed predictions for {row.model} differ from the published benchmark")
        size = path.stat().st_size
        shared_size = (config.mod_dir() / "feature_builder.joblib").stat().st_size if bundle["feature_set"] != "TEXT" else 0
        efficiency.append({"model": row.model, "macro_f1": row.macro_f1, "fit_rows": bundle["n_train"],
                           "train_time_s": row.train_time_s, "infer_time_s": row.infer_time_s,
                           "infer_ms_per_1k": row.infer_ms_per_1k, "bundle_bytes": size,
                           "shared_feature_builder_bytes": shared_size})
        off_diagonal = counts.copy()
        np.fill_diagonal(off_diagonal, 0)
        actual, guess = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)
        summaries.append({"model": row.model, "n": len(y), "errors": int(wrong.sum()), "error_rate": wrong.mean(),
                          "top_actual": config.CLASS_NAMES[actual], "top_predicted": config.CLASS_NAMES[guess],
                          "pair_errors": int(counts[actual, guess])})
        for factor, values in slices.items():
            table = pd.DataFrame({"value": values, "wrong": wrong, "actual": y}).groupby("value", sort=True)
            for value, group in table:
                errors.append({"model": row.model, "slice": factor, "value": value, "n": len(group),
                               "errors": int(group["wrong"].sum()), "error_rate": group["wrong"].mean(),
                               **{f"nova_{k + 1}_support": int((group["actual"] == k).sum()) for k in LABELS}})
    return pd.DataFrame(efficiency), pd.DataFrame(summaries), pd.DataFrame(errors)


def publish_figures(efficiency, errors):
    """Show the same class and ingredient-availability comparisons for every model."""
    folder = RESULTS / "figures" / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(RESULTS / "per_class_metrics.csv")
    recall = metrics.pivot(index="model", columns="class", values="recall").loc[efficiency["model"], config.CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    image = ax.imshow(recall, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set(xticks=range(4), xticklabels=recall.columns, yticks=range(len(recall)), yticklabels=recall.index,
           title="Recall by recorded NOVA group")
    for (i, j), value in np.ndenumerate(recall.to_numpy()):
        ax.text(j, i, f"{value:.1%}", ha="center", va="center", color="white" if value > .65 else "#122335")
    fig.colorbar(image, ax=ax, label="Recall")
    fig.savefig(folder / "recall_by_class.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    availability = errors.loc[errors["slice"] == "ingredient_text"]
    rates = availability.pivot(index="model", columns="value", values="error_rate").loc[efficiency["model"]]
    rates = rates.reindex(columns=["Present", "Missing"])
    size = availability.drop_duplicates("value").set_index("value")["n"]
    labels = {value: f"{value} ({size[value]:,} products)" for value in rates}
    rates = 100 * rates.rename(columns=labels)
    baselines = ["stratified_dummy", "majority"]
    fig, axes = plt.subplots(2, figsize=(9, 7), gridspec_kw={"height_ratios": [5, 1]}, layout="constrained")
    for ax, frame, title in zip(axes, [rates.drop(baselines), rates.loc[baselines]], ["Fitted classifiers", "Dummy baselines"]):
        frame.iloc[::-1].plot.barh(ax=ax, color=["#147c84", "#db7734"], legend=False)
        ax.set(xlabel="Products misclassified (%)", ylabel="", title=title)
    axes[0].legend(loc="lower right")
    fig.savefig(folder / "errors_by_ingredient_text.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    size_mib = (efficiency["bundle_bytes"] + efficiency["shared_feature_builder_bytes"]) / (1024 ** 2)
    ax = pd.Series(size_mib.to_numpy()[::-1], index=efficiency["model"][::-1]).plot.barh(figsize=(8.5, 6), color="#147c84")
    ax.set(xlabel="Bundle plus shared builder (MiB, logarithmic scale)", ylabel="",
           xscale="log", title="Saved prediction assets by model")
    ax.figure.savefig(folder / "model_sizes.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Export aggregate full-run evidence to the versioned submission directory."""
    config.set_mode("full")
    raw = config.res_dir()
    results = pd.read_csv(raw / "results_table.csv")
    test = load_split("test")
    with np.load(config.data_path("matrices_full.npz")) as matrices:
        if not np.array_equal(test["nova_group"].to_numpy() - 1, matrices["y_test"]):
            raise ValueError("Test rows are misaligned with the saved benchmark matrices")
        tabular = matrices["X_test"]
    if len(test) != 30_000 or len(results) != 13:
        raise ValueError("Expected the 13-model full benchmark on 30,000 held-out products")
    with threadpool_limits(limits=4):
        efficiency, summaries, errors = collect(results, test, tabular)
    for source in sorted(raw.rglob("*")):
        if source.suffix not in {".csv", ".md", ".png", ".txt", ".json"} or source.name in PRIVATE_OUTPUTS:
            continue
        relative = source.relative_to(raw)
        if any(part.startswith(".") for part in relative.parts):
            continue
        target = RESULTS / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(config.data_path("DATASET_CARD.md"), SUBMISSION / "DATASET_CARD.md")
    for name, table in [("model_efficiency", efficiency), ("error_summary", summaries), ("error_slices", errors)]:
        table.to_csv(RESULTS / f"{name}.csv", index=False)
    publish_figures(efficiency, errors)
    print(f"Published {len(results)} verified model comparisons in {RESULTS}")


if __name__ == "__main__":
    main()
