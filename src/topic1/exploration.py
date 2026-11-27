"""Create basic exploratory outputs from the cleaned, labeled dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/labeled_clean.csv")
    parser.add_argument("--target", default="nova_group")
    parser.add_argument("--output-dir", default="reports/figures")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {source}. Run src.topic1.cleaning first.")
    data = pd.read_csv(source, low_memory=False)
    if args.target not in data:
        raise ValueError(f"Target column {args.target!r} is not in {source}.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = data[args.target].value_counts().sort_index().rename_axis("nova_group").reset_index(name="count")
    counts["proportion"] = counts["count"] / counts["count"].sum()
    counts.to_csv(out / "nova_class_distribution.csv", index=False)

    features = data.drop(columns=[args.target])
    missing = features.isna().sum().rename("missing_count").to_frame()
    missing["missing_fraction"] = missing["missing_count"] / len(data)
    missing.sort_values("missing_fraction", ascending=False).to_csv(out / "feature_missingness.csv")

    numeric = features.select_dtypes(include="number")
    numeric.describe().T.to_csv(out / "numeric_summary.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts["nova_group"].astype(str), counts["count"], color="#3569a8")
    ax.set(title="Labeled products by NOVA group", xlabel="NOVA group", ylabel="Products")
    fig.tight_layout()
    fig.savefig(out / "nova_class_distribution.png", dpi=180)
    plt.close(fig)

    visible_missing = missing[missing["missing_count"] > 0].head(20).sort_values("missing_fraction")
    if not visible_missing.empty:
        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.32 * len(visible_missing))))
        ax.barh(visible_missing.index.astype(str), visible_missing["missing_fraction"], color="#bf6a3b")
        ax.set(title="Features with the most missing values (top 20)", xlabel="Fraction missing", xlim=(0, 1))
        fig.tight_layout()
        fig.savefig(out / "feature_missingness.png", dpi=180)
        plt.close(fig)

    print(f"Exploration outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
