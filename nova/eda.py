"""WHAT: Profile training data and screen for single-feature label proxies.
WHY: Missingness and class imbalance inform how to interpret model scores.
INPUTS: Train split and labelled input. OUTPUTS: Figures, tag lift and leakage scan.
RUN: python eda.py --mode fast
KEY DECISIONS:
- Use only training products for exploratory distributions and proxy screening.
"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import config
from features import FeatureBuilder
from metrics import macro_f1
from split import load_split
from utils import cli_parser, log, save_fig, save_table, seed_everything, split_tags, stratified_sample, write_summary
from matplotlib import pyplot as plt

CLASS_IDS = [1, 2, 3, 4]
TAG_COLUMNS = ["additives_tags", "ingredients_tags", "categories_tags"]


def _heatmap(df, name, label, cmap="Blues", **kwargs):
    """Save an EDA heatmap with labels and a color scale."""
    fig, ax = plt.subplots(figsize=(max(6, .6 * len(df.columns)), max(4, .29 * len(df))))
    if df.empty:
        ax.text(.5, .5, "No values available", ha="center", transform=ax.transAxes)
    else:
        art = ax.imshow(df.to_numpy(dtype=float), cmap=cmap, aspect="auto", **kwargs)
        fig.colorbar(art, ax=ax, label=label)
        ax.set(xticks=range(len(df.columns)), yticks=range(len(df)), yticklabels=df.index)
        ax.set_xticklabels(df.columns, rotation=35, ha="right")
    save_fig(fig, "eda", name)


def _distributions(df):
    """Save class, country, missingness and PNNS distributions."""
    counts = df["nova_group"].value_counts().reindex(CLASS_IDS, fill_value=0)
    fig, ax = plt.subplots()
    bars = ax.bar(config.CLASS_NAMES, counts)
    ax.bar_label(bars, labels=[f"{n:,} ({n / len(df):.1%})" for n in counts], padding=4)
    ax.set(ylabel="Training products", ylim=(0, max(counts) * 1.15))
    save_fig(fig, "eda", "class_distribution")

    countries = df["countries_tags"].map(lambda value: sorted(set(split_tags(value))))
    top = [tag for tag, _ in Counter(tag for row in countries for tag in row).most_common(10)]
    country = pd.DataFrame({"country": countries, "class": df["nova_group"]}).explode("country")
    distribution = pd.crosstab(country["country"], country["class"], normalize="index").reindex(index=top, columns=CLASS_IDS, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(distribution))
    for i, label in zip(CLASS_IDS, config.CLASS_NAMES):
        ax.bar(distribution.index, distribution[i], bottom=bottom, label=label)
        bottom += distribution[i].to_numpy()
    ax.tick_params(axis="x", rotation=30)
    ax.set(ylabel="Class share", ylim=(0, 1))
    ax.legend()
    save_fig(fig, "eda", "class_by_country")

    missing = df.isna().groupby(df["nova_group"]).mean().reindex(CLASS_IDS).T.mul(100)
    missing.columns = config.CLASS_NAMES
    _heatmap(missing, "missingness_by_class", "Missing (%)", vmin=0, vmax=100)
    pnns = pd.crosstab(df["pnns_groups_1"].fillna("Missing"), df["nova_group"], normalize="index")
    pnns = pnns.reindex(columns=CLASS_IDS, fill_value=0)
    pnns.columns = config.CLASS_NAMES
    _heatmap(pnns, "pnns_by_class", "Class share", vmin=0, vmax=1)
    return counts, missing


def _numeric_plots(df):
    """Save nutrient and ingredient/additive count distributions and correlation."""
    counts = ["additives_n", "ingredients_n"]
    for names, shape, file in [(config.NUTRIENTS, (2, 4), "nutrients_by_class"), (counts, (1, 2), "counts_by_class")]:
        fig, axes = plt.subplots(*shape, figsize=(3.7 * shape[1], 3.5 * shape[0]), squeeze=False)
        for col, ax in zip(names, axes.flat):
            per_class = [df.loc[df["nova_group"] == label, col].dropna().to_numpy() for label in CLASS_IDS]
            ax.boxplot(per_class, showfliers=False)
            ax.set_xticks(CLASS_IDS, config.CLASS_NAMES, rotation=25)
            ax.set_title(col)
            if col in config.NUTRIENTS:
                upper = df[col].quantile(.99)
                if pd.notna(upper) and upper > 0:
                    ax.set_ylim(0, upper)
        fig.tight_layout()
        save_fig(fig, "eda", file)
    _heatmap(df[config.NUTRIENTS + counts].corr(), "correlation", "Pearson r", cmap="coolwarm", vmin=-1, vmax=1)


def _tag_analysis(df, counts):
    """Plot top tags per class and return the strongest class-specific lifts."""
    group_counts, total = {}, Counter()
    for column in TAG_COLUMNS:
        by_class = {i: Counter() for i in CLASS_IDS}
        for label, value in zip(df["nova_group"], df[column]):
            by_class[label].update(set(split_tags(value)))
        for label, values in by_class.items():
            group_counts[label, column] = values
            total.update({(column, tag): size for tag, size in values.items()})
        if column == "categories_tags":
            continue
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        for i, ax in zip(CLASS_IDS, axes.flat):
            pairs = sorted(by_class[i].items(), key=lambda item: (-item[1], item[0]))[:15][::-1]
            ax.barh([tag for tag, _ in pairs], [100 * n / counts[i] for _, n in pairs])
            ax.set(title=config.CLASS_NAMES[i - 1], xlabel="Training products containing tag (%)")
        fig.tight_layout()
        save_fig(fig, "eda", f"top_{column.removesuffix('_tags')}_by_class")
    rows = []
    for i in CLASS_IDS:
        values = []
        for (column, tag), n in total.items():
            if n >= config.MIN_TAG_COUNT and counts[i]:
                class_n = group_counts[i, column][tag]
                values.append((i, column, tag, n, class_n, (class_n / counts[i]) / (n / len(df))))
        rows.extend(sorted(values, key=lambda row: (-row[-1], -row[-2], row[2]))[:20])
    table = pd.DataFrame(rows, columns=["nova_group", "column", "tag", "products", "class_products", "lift"])
    save_table(table, "tag_lift")
    return table


def _leakage_scan(df):
    """Score small class-balanced trees on individual train features."""
    data = stratified_sample(df, config.cfg()["analysis_rows"])
    y = data["nova_group"].to_numpy(dtype=int) - 1
    folds = list(StratifiedKFold(3, shuffle=True, random_state=config.SEED).split(y, y))
    builder = FeatureBuilder(["N", "M"]).fit(data)
    features = {name: values for name, values in zip(builder.feature_names_, builder.transform(data).T)
                if not name.startswith("M__countries:")}
    tag_rows = {col: data[col].map(lambda val: set(split_tags(val))).tolist() for col in TAG_COLUMNS}
    frequency = Counter((col, tag) for col, rows in tag_rows.items() for value in rows for tag in value)
    ranked = sorted(frequency, key=lambda key: (-frequency[key], key))[:200]
    for col, tag in ranked:
        features[f"{col}:{tag}"] = np.fromiter((tag in row for row in tag_rows[col]), np.float32, len(data))
    scores = []
    for name, values in features.items():
        X = values.reshape(-1, 1)
        fold_scores = []
        for train, val in folds:
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            model = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=config.SEED)
            model.fit(imputer.fit_transform(X[train]), y[train])
            fold_scores.append(macro_f1(y[val], model.predict(imputer.transform(X[val]))))
        scores.append((name, np.mean(fold_scores)))
    table = pd.DataFrame(scores, columns=["feature", "macro_f1"]).sort_values("macro_f1", ascending=False)
    save_table(table, "leakage_scan")
    return table.loc[table["macro_f1"] >= .85, "feature"].tolist()


def main(mode: str) -> None:
    """Run training EDA, record pre-clean data counts and publish a summary."""
    config.set_mode(mode)
    seed_everything()
    train = load_split("train")
    labelled = pd.read_parquet(config.data_path("labelled.parquet"), columns=["code", "nova_group"])
    counts, missing = _distributions(train)
    _numeric_plots(train)
    lifts = _tag_analysis(train, counts)
    flags = _leakage_scan(train)
    lines = [f"- Source labelled rows: {len(labelled):,}, duplicate barcodes: {labelled['code'].duplicated().sum():,}.",
             "- Training class shares: " + ", ".join(f"NOVA {i}: {counts[i] / len(train):.1%}" for i in CLASS_IDS),
             "- Highest mean missingness: " + ", ".join(missing.mean(axis=1).nlargest(5).index),
             "- Largest between-class missingness differences: " + ", ".join((missing.max(axis=1) - missing.min(axis=1)).nlargest(5).index)]
    for i, rows in lifts.groupby("nova_group"):
        lines.append(f"- NOVA {i} highest-lift tags: " + ", ".join(f"{row.tag} ({row.lift:.2f}×)" for row in rows.head(3).itertuples()))
    lines.append("- Inspect — possible label proxy: " + ", ".join(flags) if flags else "- No single feature reached macro-F1 0.85 in the leakage scan.")
    write_summary("eda", lines)
    log("eda", f"Saved training EDA for {len(train):,} rows")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
