"""WHAT: Encode nutrition, tags, categories, metadata and ingredient text.
WHY: Train-fitted vocabularies keep held-out products out of feature construction.
INPUTS: Clean train/test rows. OUTPUTS: Feature builder, matrices and feature list.
RUN: python features.py --mode fast
KEY DECISIONS:
- Give unseen and missing PNNS values separate columns.
- Exclude Nutri-Score because it is derived from nutrition.
"""

from collections import Counter
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from split import load_split
from utils import atomic_path, cli_parser, log, save_table, seed_everything, split_tags

TAG_KEYS = {"A": ["additives"], "I": ["ingredients"], "C": ["categories", "food_groups"], "M": ["countries"]}
PNNS = ("pnns_groups_1", "pnns_groups_2")
FORBIDDEN = re.compile("nova|ultra", re.IGNORECASE)


def _series(df, col):
    """Return an optional column or a same-index missing series."""
    return df[col] if col in df else pd.Series(np.nan, index=df.index)


def _numeric(df, col):
    """Extract finite float32 values, preserving invalid entries as missing."""
    values = pd.to_numeric(_series(df, col), errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
    return np.where(np.isfinite(values), values, np.nan).astype(np.float32, copy=False)


def _present(df, col):
    """Indicate whether each row has a nonempty string in a column."""
    return _series(df, col).astype("string").fillna("").str.strip().ne("").to_numpy(dtype=np.float32)


def _ratio(top, bottom):
    """Divide finite quantities only where the denominator is positive."""
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)
    return np.where(np.isfinite(values), values, np.nan)


def _brands(df):
    """Return brand keys with unbranded entries mapped to an empty key."""
    brands = _series(df, "brand_norm").astype("string").fillna("")
    return brands.mask(brands.str.startswith("__nobrand__"), "")


class FeatureBuilder:
    """Fit vocabularies and produce a stable, dense feature matrix."""

    def __init__(self, groups: list[str] = config.GROUPS):
        """Select feature groups in their canonical order."""
        unknown = set(groups) - set(config.GROUPS)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        self.groups = [group for group in config.GROUPS if group in groups]

    def fit(self, df_train: pd.DataFrame) -> "FeatureBuilder":
        """Learn tag vocabularies, PNNS levels and brand counts from training rows."""
        self.vocab_ = {}
        for group in self.groups:
            for key in TAG_KEYS.get(group, ()):
                counts = Counter(tag for raw in _series(df_train, f"{key}_tags") for tag in set(split_tags(raw))
                                 if not FORBIDDEN.search(tag))
                tags = [tag for tag, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                        if count >= config.MIN_TAG_COUNT][:config.TOPK[key]]
                self.vocab_[key] = {tag: i for i, tag in enumerate(tags)}
        self.levels_ = {}
        if "C" in self.groups:
            for col in PNNS:
                counts = _series(df_train, col).value_counts()
                levels = sorted(str(value) for value in counts[counts >= config.MIN_TAG_COUNT].index
                                if str(value) not in {"__other__", "__missing__"} and not FORBIDDEN.search(str(value)))
                self.levels_[col] = levels + ["__other__", "__missing__"]
        self.brand_counts_ = _brands(df_train).value_counts().drop("", errors="ignore").to_dict() if "M" in self.groups else {}
        tags = {group: [f"{key}:{tag}" for key in keys for tag in self.vocab_.get(key, {})]
                for group, keys in TAG_KEYS.items()}
        names = {
            "N": config.NUTRIENTS + ["sugars_to_carbohydrates", "saturated_fat_to_fat", "fiber_to_carbohydrates",
                                     "proteins_kcal_share", "energy_inconsistent"]
            + [f"miss_{col}" for col in config.NUTRIENTS] + ["n_missing"],
            "A": ["additives_n"] + tags["A"], "I": ["ingredients_n", "has_ingredients_text"] + tags["I"],
            "C": [f"{col}:{level}" for col in PNNS for level in self.levels_.get(col, [])] + tags["C"],
            "M": ["n_countries"] + tags["M"] + ["log_brand_freq", "completeness", "log_scans", "has_product_name"],
        }
        self.feature_names_ = [f"{group}__{name}" for group in self.groups for name in names[group]]
        self.feature_groups_ = [group for group in self.groups for _ in names[group]]
        assert all(not FORBIDDEN.search(name) for name in self.feature_names_), "Target-like feature name"
        return self

    def _multi_hot(self, rows, key):
        """Encode membership in the training vocabulary as a float32 block."""
        vocab = self.vocab_[key]
        encoded = np.zeros((len(rows), len(vocab)), dtype=np.float32)
        for index, tags in enumerate(rows):
            for tag in tags:
                if tag in vocab:
                    encoded[index, vocab[tag]] = 1
        return encoded

    def _category(self, df, col):
        """Encode each PNNS value using its known level or a reserved bucket."""
        levels = self.levels_[col]
        indices = {value: i for i, value in enumerate(levels[:-2])}
        values = _series(df, col).astype("string")
        codes = values.map(indices).fillna(len(levels) - 2).where(values.notna(), len(levels) - 1)
        result = np.zeros((len(df), len(levels)), dtype=np.float32)
        result[np.arange(len(df)), codes.to_numpy(dtype=int)] = 1
        return result

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Encode rows in the fitted schema, with NaNs in continuous fields only."""
        blocks = []
        for group in self.groups:
            tags = {key: _series(df, f"{key}_tags").map(split_tags) for key in TAG_KEYS.get(group, ())}
            if group == "N":
                nutrients = [_numeric(df, col) for col in config.NUTRIENTS]
                energy, fat, sat, carbs, sugar, fiber, protein, _ = nutrients
                missing = np.isnan(np.column_stack(nutrients))
                blocks.extend([*nutrients, _ratio(sugar, carbs), _ratio(sat, fat), _ratio(fiber, carbs),
                               _ratio(4 * protein, energy), np.nan_to_num(_numeric(df, "energy_inconsistent")),
                               missing, missing.sum(axis=1)])
            elif group in ("A", "I"):
                count = "additives_n" if group == "A" else "ingredients_n"
                blocks.append(np.nan_to_num(_numeric(df, count)))
                if group == "I":
                    blocks.append(_present(df, "ingredients_text"))
            elif group == "C":
                blocks.extend(self._category(df, col) for col in PNNS)
            else:
                blocks.append(tags["countries"].map(len).to_numpy())
            blocks.extend(self._multi_hot(rows, key) for key, rows in tags.items())
            if group == "M":
                scans = _numeric(df, "unique_scans_n")
                blocks.extend([np.log1p(_brands(df).map(self.brand_counts_).fillna(0).to_numpy(dtype=np.float32)),
                               _numeric(df, "completeness"), np.log1p(np.where(scans >= 0, scans, np.nan)),
                               _present(df, "product_name")])
        if not blocks:
            return np.empty((len(df), 0), dtype=np.float32)
        return np.column_stack([block.astype(np.float32, copy=False) for block in blocks])

    def group_mask(self, groups: list[str]) -> np.ndarray:
        """Return a Boolean column mask for the requested information groups."""
        return np.isin(self.feature_groups_, list(groups))


class TextFeaturizer:
    """Fit character n-gram TF-IDF on ingredient text."""

    def fit(self, df_train) -> "TextFeaturizer":
        """Learn character n-grams from the supplied training rows."""
        options = dict(analyzer="char_wb", ngram_range=(3, 5), max_features=5000 if config.MODE == "smoke" else 50000,
                       min_df=max(2, config.MIN_TAG_COUNT // 4), sublinear_tf=True, lowercase=True, dtype=np.float32)
        text = _series(df_train, "ingredients_text").fillna("").astype(str)
        self.vectorizer_ = TfidfVectorizer(**options)
        try:
            self.vectorizer_.fit(text)
        except ValueError as exc:
            if not any(phrase in str(exc) for phrase in ("empty vocabulary", "no terms remain", "max_df corresponds")):
                raise
            # One impossible character n-gram represents datasets without usable text.
            self.vectorizer_ = TfidfVectorizer(vocabulary={"\0": 0}, **options).fit([""])
        return self

    def transform(self, df):
        """Return a CSR float32 matrix for the supplied ingredient text."""
        return self.vectorizer_.transform(_series(df, "ingredients_text").fillna("").astype(str)).tocsr()


def build_and_save(mode: str) -> None:
    """Fit the builder on train, transform both splits and save aligned artifacts."""
    config.set_mode(mode)
    seed_everything()
    train, test = load_split("train"), load_split("test")
    builder = FeatureBuilder().fit(train)
    save_table(pd.DataFrame({"name": builder.feature_names_, "group": builder.feature_groups_}), "feature_list")
    with atomic_path(config.mod_dir() / "feature_builder.joblib") as temp:
        joblib.dump(builder, temp)
    with atomic_path(config.data_path(f"matrices_{mode}.npz")) as temp:
        np.savez_compressed(temp, X_train=builder.transform(train), X_test=builder.transform(test),
                            y_train=train["nova_group"].to_numpy(dtype=np.int64) - 1,
                            y_test=test["nova_group"].to_numpy(dtype=np.int64) - 1,
                            groups_train=train["brand_norm"].to_numpy(dtype=str))
    log("features", f"{len(train):,} train, {len(test):,} test, columns by group {dict(Counter(builder.feature_groups_))}")


def load_builder() -> FeatureBuilder:
    """Load the mode's fitted feature builder."""
    return joblib.load(config.mod_dir() / "feature_builder.joblib")


def load_training() -> dict:
    """Load train arrays without reading held-out arrays from the archive."""
    with np.load(config.data_path(f"matrices_{config.MODE}.npz")) as archive:
        return {key: archive[key] for key in ("X_train", "y_train", "groups_train")}


def load_matrices() -> dict:
    """Load train/test arrays and their feature schema."""
    with np.load(config.data_path(f"matrices_{config.MODE}.npz")) as archive:
        matrices = dict(archive)
    builder = load_builder()
    return dict(matrices, feature_names=builder.feature_names_, feature_groups=builder.feature_groups_)


def main(mode: str) -> None:
    """Build the selected mode's feature artifacts."""
    build_and_save(mode)


if __name__ == "__main__":
    from features import main as build_features

    build_features(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
