"""Load and prepare a labeled Open Food Facts export for NOVA classification.

This step performs label validation and exact barcode de-duplication only.
Learned imputation/encoding/scaling belongs in a model Pipeline after splitting.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_CANDIDATES = ("nova_group", "nova_group_en")
BARCODE_CANDIDATES = ("code", "barcode")
FEATURE_CANDIDATES = (
    "product_name",
    "ingredients_text",
    "categories_tags",
    "additives_n",
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
)


def find_input(requested: str | None, raw_dir: Path) -> Path:
    if requested:
        path = Path(requested)
        if not path.is_file():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        return path
    candidates = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".parquet", ".gz"}
        and not p.name.endswith(".gitkeep")
    ) if raw_dir.exists() else []
    if len(candidates) != 1:
        names = ", ".join(str(p) for p in candidates) or "none"
        raise FileNotFoundError(
            f"Expected exactly one OFF export in {raw_dir}; found {names}. "
            "Pass its path with --input."
        )
    return candidates[0]


def choose_column(columns: pd.Index, requested: str | None, candidates: tuple[str, ...], role: str) -> str:
    if requested:
        if requested not in columns:
            raise ValueError(f"{role} column {requested!r} was not found in the export.")
        return requested
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(
        f"Could not find the {role} column. Available columns include: "
        + ", ".join(map(str, columns[:40]))
    )


def read_off(
    path: Path, target_requested: str | None, barcode_requested: str | None,
    sample_size: int, seed: int, chunk_size: int = 50_000,
) -> tuple[pd.DataFrame, str, str | None, dict]:
    """Read only relevant columns and reservoir-sample labeled CSV rows by chunks.

    A fixed-size uniform reservoir avoids loading the multi-gigabyte OFF dump into
    memory. Full row/label counts are still tallied while scanning the CSV.
    """
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".parquet":
        raw_all = pd.read_parquet(path)
        target = choose_column(raw_all.columns, target_requested, TARGET_CANDIDATES, "NOVA target")
        barcode = next((c for c in ((barcode_requested,) if barcode_requested else BARCODE_CANDIDATES)
                        if c in raw_all.columns), None)
        if barcode_requested and barcode is None:
            raise ValueError(f"Barcode column {barcode_requested!r} was not found.")
        selected = list(dict.fromkeys(([barcode] if barcode else []) + [target]
                                      + [c for c in FEATURE_CANDIDATES if c in raw_all.columns]))
        raw = raw_all.loc[:, selected]
        labels = pd.to_numeric(raw[target], errors="coerce")
        valid = labels.isin([1, 2, 3, 4])
        eligible = raw.loc[valid].copy()
        valid_labels = labels.loc[valid].astype("int8")
        class_counts = {str(k): int(v) for k, v in valid_labels.value_counts().sort_index().items()}
        sample = eligible.sample(n=min(sample_size, len(eligible)), random_state=seed)
        metadata = {
            "source_rows_scanned": int(len(raw)),
            "source_rows_without_valid_nova_1_to_4": int((~valid).sum()),
            "source_valid_labeled_rows": int(valid.sum()),
            "source_nova_class_counts": class_counts,
            "sample_size_limit": sample_size,
            "sample_method": "uniform random sample without replacement from rows with valid NOVA 1-4; fixed seed",
            "sampled_rows_before_barcode_deduplication": int(len(sample)),
        }
        return sample, target, barcode, metadata

    compression = "gzip" if ".gz" in suffixes else "infer"
    opener = gzip.open if ".gz" in suffixes else open
    with opener(path, "rb") as stream:
        first_line = stream.readline(1024 * 1024).decode("utf-8-sig", errors="replace")
    sep = "\t" if first_line.count("\t") >= first_line.count(",") else ","
    header = pd.read_csv(path, sep=sep, compression=compression, nrows=0).columns
    target = choose_column(header, target_requested, TARGET_CANDIDATES, "NOVA target")
    barcode = next((c for c in ((barcode_requested,) if barcode_requested else BARCODE_CANDIDATES)
                    if c in header), None)
    if barcode_requested and barcode is None:
        raise ValueError(f"Barcode column {barcode_requested!r} was not found.")
    feature_cols = [c for c in FEATURE_CANDIDATES if c in header]
    if not feature_cols:
        raise ValueError("None of the configured candidate feature fields are in the export.")
    selected = list(dict.fromkeys(([barcode] if barcode else []) + [target] + feature_cols))
    text_cols = {c: "string" for c in selected
                 if c in {barcode, "product_name", "ingredients_text", "categories_tags", target}}

    rng = np.random.default_rng(seed)
    reservoir = pd.DataFrame()
    scanned = invalid = valid_count = 0
    source_duplicate_rows = source_duplicate_groups = 0
    seen_codes: set[str] = set()
    duplicate_codes: set[str] = set()
    class_totals: dict[str, int] = {}
    unique_class_totals: dict[str, int] = {}
    for chunk in pd.read_csv(
        path, sep=sep, compression=compression, usecols=selected, dtype=text_cols,
        chunksize=chunk_size, low_memory=False,
    ):
        scanned += len(chunk)
        labels = pd.to_numeric(chunk[target], errors="coerce")
        valid = labels.isin([1, 2, 3, 4])
        invalid += int((~valid).sum())
        valid_chunk = chunk.loc[valid].copy()
        if valid_chunk.empty:
            continue
        valid_labels = labels.loc[valid].astype("int8")
        for group, count in valid_labels.value_counts().items():
            key = str(int(group))
            class_totals[key] = class_totals.get(key, 0) + int(count)
        valid_count += len(valid_chunk)
        valid_chunk[target] = valid_labels
        if barcode:
            codes = valid_chunk[barcode].astype("string").str.strip()
            has_code = codes.notna() & codes.ne("")
            duplicate_mask = has_code & (codes.duplicated(keep="first") | codes.isin(seen_codes))
            source_duplicate_rows += int(duplicate_mask.sum())
            repeated_now = set(codes.loc[duplicate_mask].astype(str))
            source_duplicate_groups += len(repeated_now - duplicate_codes)
            duplicate_codes.update(repeated_now)
            new_codes = codes.loc[has_code & ~duplicate_mask].astype(str).tolist()
            seen_codes.update(new_codes)
            valid_chunk[barcode] = codes
            valid_chunk = valid_chunk.loc[~duplicate_mask].copy()
        for group, count in valid_chunk[target].value_counts().items():
            key = str(int(group))
            unique_class_totals[key] = unique_class_totals.get(key, 0) + int(count)
        valid_chunk["__sample_key"] = rng.random(len(valid_chunk))
        reservoir = pd.concat([reservoir, valid_chunk], ignore_index=True)
        if len(reservoir) > sample_size:
            reservoir = reservoir.nsmallest(sample_size, "__sample_key").reset_index(drop=True)
    if scanned == 0:
        raise ValueError("The input export contains no data rows.")
    sample = reservoir.drop(columns=["__sample_key"]).reset_index(drop=True)
    metadata = {
        "source_rows_scanned": int(scanned),
        "source_rows_without_valid_nova_1_to_4": int(invalid),
        "source_valid_labeled_rows": int(valid_count),
        "source_nova_class_counts": dict(sorted(class_totals.items(), key=lambda x: int(x[0]))),
        "source_unique_labeled_rows_after_barcode_deduplication": int(sum(unique_class_totals.values())),
        "source_unique_nova_class_counts": dict(sorted(unique_class_totals.items(), key=lambda x: int(x[0]))),
        "source_duplicate_barcode_rows_skipped": source_duplicate_rows,
        "source_duplicate_barcode_groups": source_duplicate_groups,
        "sample_size_limit": sample_size,
        "sample_method": "uniform reservoir sample without replacement after first-valid-row barcode de-duplication; rows without a barcode remain distinct; fixed seed",
        "sampled_rows_before_barcode_deduplication": int(len(sample)),
        "csv_chunk_size": chunk_size,
    }
    return sample, target, barcode, metadata


def prepare(raw: pd.DataFrame, target_col: str, barcode_col: str | None) -> tuple[pd.DataFrame, dict]:
    # Keep only plausible predictors plus identifiers and the target. The target is
    # never included in X. Preserve available columns and their original names.
    feature_cols = [c for c in FEATURE_CANDIDATES if c in raw.columns]
    if not feature_cols:
        raise ValueError("None of the configured candidate feature fields are in the export.")
    keep = list(dict.fromkeys(([barcode_col] if barcode_col else []) + [target_col] + feature_cols))
    frame = raw.loc[:, keep].copy()
    before = len(frame)

    labels = pd.to_numeric(frame[target_col], errors="coerce")
    valid_label = labels.isin([1, 2, 3, 4])
    invalid_labels = int((~valid_label).sum())
    frame = frame.loc[valid_label].copy()
    frame[target_col] = labels.loc[valid_label].astype("int8")

    # Convert known numeric predictors without inventing replacement values.
    numeric_cols = [c for c in feature_cols if c not in {"product_name", "ingredients_text", "categories_tags"}]
    numeric_missing_before = frame[numeric_cols].isna().sum().to_dict()
    for col in numeric_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    numeric_missing_after = frame[numeric_cols].isna().sum().to_dict()
    for col in ("product_name", "ingredients_text", "categories_tags"):
        if col in frame.columns:
            frame[col] = frame[col].astype("string").str.strip().replace("", pd.NA)

    duplicate_rows_removed = 0
    duplicate_barcode_groups = 0
    conflicting_nova_barcode_groups = 0
    if barcode_col:
        codes = frame[barcode_col].astype("string").str.strip()
        has_code = codes.notna() & codes.ne("")
        frame[barcode_col] = codes
        barcode_labels = frame.loc[has_code].groupby(barcode_col, dropna=False)[target_col]
        barcode_group_sizes = barcode_labels.size()
        duplicate_barcode_groups = int((barcode_group_sizes > 1).sum())
        conflicting_nova_barcode_groups = int((barcode_labels.nunique() > 1).sum())
        # For repeated barcodes, retain the row with the most available candidate
        # predictors. Stable sorting means ties retain the first source row.
        frame["__source_order"] = range(len(frame))
        frame["__completeness"] = frame[feature_cols].notna().sum(axis=1)
        coded = frame.loc[has_code].sort_values(
            ["__completeness", "__source_order"], ascending=[False, True], kind="stable"
        )
        deduped = coded.drop_duplicates(subset=[barcode_col], keep="first")
        duplicate_rows_removed = len(coded) - len(deduped)
        uncoded = frame.loc[~has_code]
        frame = pd.concat([deduped, uncoded], axis=0).sort_values("__source_order", kind="stable")
        frame = frame.drop(columns=["__source_order", "__completeness"])

    summary = {
        "input_rows": int(before),
        "rows_without_valid_nova_1_to_4_removed": invalid_labels,
        "duplicate_barcode_groups": duplicate_barcode_groups,
        "duplicate_barcode_rows_removed": int(duplicate_rows_removed),
        "duplicate_barcode_groups_with_conflicting_nova_labels": conflicting_nova_barcode_groups,
        "output_rows": int(len(frame)),
        "target_column": target_col,
        "barcode_column": barcode_col,
        "feature_columns": feature_cols,
        "numeric_missing_before_coercion": {k: int(v) for k, v in numeric_missing_before.items()},
        "numeric_missing_after_coercion": {k: int(v) for k, v in numeric_missing_after.items()},
        "nova_class_counts": {str(k): int(v) for k, v in frame[target_col].value_counts().sort_index().items()},
        "feature_missing_counts": {k: int(v) for k, v in frame[feature_cols].isna().sum().items()},
    }
    return frame.reset_index(drop=True), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to a local OFF TSV/CSV/Parquet export")
    parser.add_argument("--target", help="Target column; auto-detects nova_group by default")
    parser.add_argument("--barcode", help="Barcode column; auto-detects code by default")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=100_000,
                        help="Maximum labeled rows sampled from the export (default: 100000)")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    if args.sample_size < 1:
        raise ValueError("--sample-size must be at least 1.")

    root = Path.cwd()
    source = find_input(args.input, root / "data" / "raw")
    raw, target, barcode, scan_summary = read_off(
        source, args.target, args.barcode, args.sample_size, args.seed
    )

    clean, summary = prepare(raw, target, barcode)
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if clean[target].value_counts().min() < 2:
        raise ValueError("Each NOVA class needs at least two rows for a stratified split.")
    train, test = train_test_split(
        clean, test_size=args.test_size, random_state=args.seed,
        stratify=clean[target],
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / "labeled_clean.csv", index=False)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    summary.update(scan_summary)
    summary.update({
        "source_file": str(source),
        "split": "stratified random holdout",
        "test_fraction": args.test_size,
        "random_seed": args.seed,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_class_counts": {str(k): int(v) for k, v in train[target].value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in test[target].value_counts().sort_index().items()},
        "note": "Imputation, encoding, scaling, feature selection, and resampling are not performed here; fit them on training data inside a model pipeline.",
    })
    (out / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"field": summary["feature_missing_counts"].keys(),
                  "missing_count": summary["feature_missing_counts"].values()}).to_csv(
        out / "missingness.csv", index=False
    )
    print(json.dumps(summary, indent=2))
    print(f"\nWrote cleaned data and split files to {out.resolve()}")


if __name__ == "__main__":
    main()
