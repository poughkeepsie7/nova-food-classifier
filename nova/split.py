"""WHAT: Build deterministic, disjoint train and test splits by brand.
WHY: Related products from the same brand can inflate random-split scores.
INPUTS: clean.parquet. OUTPUTS: split JSON and class-balance audit.
RUN: python split.py --mode fast
KEY DECISIONS:
- Store only barcodes so every downstream step can recover the same ordering.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from utils import cli_parser, load_json, log, save_json, save_table, seed_everything, stratified_sample, write_summary


def group_folds(y, groups, n_splits: int):
    """Return deterministic stratified folds that keep each brand together."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


def make_split(mode: str) -> dict:
    """Create and save a mode-specific five-fold brand-disjoint holdout."""
    config.set_mode(mode)
    seed_everything()
    df = pd.read_parquet(config.data_path("clean.parquet"), columns=["code", "nova_group", "brand_norm"])
    df = stratified_sample(df, config.cfg()["max_rows"])
    train_idx, test_idx = group_folds(df["nova_group"], df["brand_norm"], 5)[0]
    if not len(train_idx) or not len(test_idx):
        raise ValueError("The first brand-grouped fold is empty. Check the number and size of brand groups.")
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    for col in ("code", "brand_norm"):
        if set(train[col]) & set(test[col]):
            raise ValueError(f"Train and test overlap on {col}")
    labels = [1, 2, 3, 4]
    train_share = train["nova_group"].value_counts(normalize=True).reindex(labels, fill_value=0)
    test_share = test["nova_group"].value_counts(normalize=True).reindex(labels, fill_value=0)
    difference = train_share.sub(test_share).abs()
    if difference.ge(.03).any():
        message = f"Class-share difference must stay under 3 percentage points: {(100 * difference).round(2).to_dict()}"
        if mode != "smoke":
            raise ValueError(message)
        log("split", f"Warning: {message}")
    table = pd.DataFrame({"class": config.CLASS_NAMES,
                          "train_count": train["nova_group"].value_counts().reindex(labels, fill_value=0).to_numpy(),
                          "test_count": test["nova_group"].value_counts().reindex(labels, fill_value=0).to_numpy(),
                          "train_percent": 100 * train_share.to_numpy(), "test_percent": 100 * test_share.to_numpy()})
    paths = {"train_codes": train["code"].tolist(), "test_codes": test["code"].tolist()}
    message = f"{len(train):,} train and {len(test):,} test products with disjoint brands."
    save_table(table, "split_summary")
    write_summary("split", [message, f"Largest class-share difference: {100 * difference.max():.2f} percentage points."])
    save_json(paths, config.data_path(f"split_{mode}.json"))
    log("split", message)
    return paths


def load_split(which: str = "train") -> pd.DataFrame:
    """Load one split in saved barcode order using Parquet predicate pushdown."""
    if which not in ("train", "test"):
        raise ValueError(f"Unknown split: {which}")
    codes = load_json(config.data_path(f"split_{config.MODE}.json"))[f"{which}_codes"]
    df = pd.read_parquet(config.data_path("clean.parquet"), engine="pyarrow", filters=[("code", "in", codes)])
    return df.set_index("code").loc[codes].reset_index()


def cv_splitter(df_train: pd.DataFrame, n_splits: int):
    """Return stratified brand-grouped CV indices for the supplied train rows."""
    return group_folds(df_train["nova_group"], df_train["brand_norm"], n_splits)


def main(mode: str) -> None:
    """Create the selected mode's train/test split."""
    make_split(mode)


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
