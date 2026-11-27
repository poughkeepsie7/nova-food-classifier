"""WHAT: Validate and normalize labelled products.
WHY: Implausible measurements and duplicate products distort training and evaluation.
INPUTS: labelled.parquet. OUTPUTS: clean.parquet and cleaning_log.csv.
RUN: python data_clean.py --mode fast
KEY DECISIONS:
- Preserve missingness and record the count affected by each rule.
"""

import re

import numpy as np
import pandas as pd

import config
from utils import atomic_path, cli_parser, load_json, log, save_json, save_table, seed_everything, split_tags, write_summary

LEAK_TAG = re.compile(r"nova|ultra[-_ ]?processed", re.IGNORECASE)


def clean_products(df: pd.DataFrame) -> tuple:
    """Return cleaned products and an audit table in rule execution order."""
    df = df.copy()
    audit = []

    def record(rule, count, description):
        """Record how many distinct rows were affected by a cleaning rule."""
        audit.append((rule, int(count), description))

    numeric = {*config.NUTRIENTS, "sodium_100g", "additives_n", "completeness", "unique_scans_n"}
    source = [config.canonical(col) for col in config.WANTED_COLUMNS]
    text = [col for col in source if col not in numeric | {"nova_group"}]
    changed = pd.Series(False, index=df.index)
    for col in set(text) & set(df.columns):
        before = df[col].astype("string")
        after = before.str.strip().replace("", pd.NA)
        changed |= before.notna() & before.ne(after).fillna(True)
        df[col] = after
    record("strip_strings", changed.sum(), "Trim whitespace and treat empty strings as missing")
    valid_code = df["code"].notna()
    record("missing_code", (~valid_code).sum(), "Drop products without a usable barcode")
    df = df.loc[valid_code].copy()
    duplicate = df["code"].duplicated(keep=False)
    candidates = df.loc[duplicate]
    ordered = candidates.notna().sum(axis=1).sort_values(ascending=False, kind="stable").index
    drop = candidates.loc[ordered, "code"].duplicated().loc[lambda mask: mask].index
    df = df.drop(index=drop)
    record("deduplicate_code", len(drop), "Keep the most complete row for a barcode, breaking ties by source order")

    missing = [col for col in source if col not in df]
    for col in missing:
        df[col] = np.nan if col in numeric else pd.Series(pd.NA, index=df.index, dtype="string")
    cols = config.NUTRIENTS
    upper = pd.Series({col: 900 if col == "energy_kcal_100g" else 100 for col in cols})
    invalid = df[cols].lt(0) | df[cols].gt(upper)
    df[cols] = df[cols].mask(invalid)
    record("nutrient_range", invalid.any(axis=1).sum(), "Clear values outside physical mass/energy bounds")
    for part, total in [("sugars_100g", "carbohydrates_100g"), ("saturated_fat_100g", "fat_100g")]:
        invalid = df[part].gt(df[total])
        df.loc[invalid, part] = np.nan
        record(f"{part}_exceeds_total", invalid.sum(), f"Clear {part} when it exceeds {total}")
    mass_cols = ["fat_100g", "carbohydrates_100g", "proteins_100g", "fiber_100g", "salt_100g"]
    mass = df[mass_cols]
    invalid = mass.count(axis=1).ge(3) & mass.sum(axis=1).gt(105)
    df.loc[invalid, mass_cols] = np.nan
    record("mass_balance", invalid.sum(), "Clear suspect mass values when at least three sum to more than 105 g")
    estimated_salt = df["sodium_100g"] * 2.5
    fill = df["salt_100g"].isna() & estimated_salt.between(0, 100)
    df.loc[fill, "salt_100g"] = estimated_salt[fill]
    df = df.drop(columns="sodium_100g")
    record("sodium_to_salt", fill.sum(), "Fill missing salt using plausible sodium × 2.5, then drop sodium")
    estimated_energy = (9 * df["fat_100g"] + 4 * df["carbohydrates_100g"]
                        + 4 * df["proteins_100g"] + 2 * df["fiber_100g"].fillna(0))
    energy = df["energy_kcal_100g"]
    df["energy_inconsistent"] = (energy.sub(estimated_energy).abs() > .5 * energy.clip(lower=1)).astype("int8")
    record("energy_inconsistent", df["energy_inconsistent"].sum(), "Flag energy differing from the nutrient estimate by over 50%")

    affected = pd.Series(False, index=df.index)
    for col in config.TAG_COLS:
        flagged = df[col].str.contains(LEAK_TAG, na=False)
        df.loc[flagged, col] = df.loc[flagged, col].map(
            lambda value: ",".join(tag for tag in split_tags(value) if not LEAK_TAG.search(tag)) or pd.NA)
        affected |= flagged
    record("remove_label_tags", affected.sum(), "Remove explicit NOVA and ultra-processed tags")
    first = df["brands"].str.split(",", n=1).str[0].str.strip().str.lower().replace("", pd.NA)
    df["brand_norm"] = first.fillna("__nobrand__" + df["code"])
    record("normalize_brand", len(df), f"Use first brand, with {first.isna().sum():,} unique unbranded groups")
    for tag, count in [("ingredients_tags", "ingredients_n"), ("additives_tags", "additives_n")]:
        if count not in df:
            df[count] = np.nan
        fill = df[tag].notna() & df[count].isna()
        df.loc[fill, count] = df.loc[fill, tag].map(lambda value: len(split_tags(value))).astype(float)
        record(f"derive_{count}", fill.sum(), f"Count comma-separated values in {tag}")
    record("add_optional_columns", len(df) if missing else 0, "Missing source columns filled with NaN: " + (", ".join(missing) or "none"))
    return df.reset_index(drop=True), pd.DataFrame(audit, columns=["rule", "rows_affected", "description"])


def publish_audit() -> None:
    """Publish the shared clean snapshot's audit in the current mode's results."""
    path = config.data_path("cleaning_audit.json")
    if path.exists():
        audit = load_json(path)
        save_table(pd.DataFrame(audit["rules"], columns=["rule", "rows_affected", "description"]), "cleaning_log")
        write_summary("clean", [audit["summary"], "See cleaning_log.csv for rule-level counts."])


def main(mode: str) -> None:
    """Clean the labelled input and write the audit before publishing Parquet."""
    config.set_mode(mode)
    seed_everything()
    labelled = pd.read_parquet(config.data_path("labelled.parquet"))
    before = labelled["nova_group"].value_counts().sort_index().to_dict()
    clean, audit = clean_products(labelled)
    after = clean["nova_group"].value_counts().sort_index().to_dict()
    counts = f"Rows {len(labelled):,} to {len(clean):,}. Class counts {before} to {after}."
    with atomic_path(config.data_path("clean.parquet")) as temp:
        clean.to_parquet(temp, index=False)
        save_json({"summary": counts, "rules": audit.to_dict("records")}, config.data_path("cleaning_audit.json"))
        publish_audit()
    log("clean", counts)


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
