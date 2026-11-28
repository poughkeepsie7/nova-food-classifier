"""WHAT: Generate a small synthetic product dataset.
WHY: Smoke mode exercises the pipeline without downloading OFF data.
INPUTS: A random seed. OUTPUTS: data/smoke/labelled.parquet.
RUN: python synthetic.py --mode smoke
KEY DECISIONS:
- Generate features from the underlying class before introducing label noise.
"""

import numpy as np
import pandas as pd

import config
from utils import atomic_path, cli_parser, log, seed_everything


def main(mode: str) -> None:
    """Generate 6,000 products and write the isolated smoke input."""
    config.set_mode(mode)
    seed_everything()
    if mode != "smoke":
        raise ValueError("Synthetic inputs are available only in smoke mode")
    rng = np.random.default_rng(config.SEED)
    n = 6000
    groups = rng.choice([1, 2, 3, 4], n, p=[.18, .05, .20, .57])
    labels = groups.copy()
    noisy = rng.choice(n, n // 10, replace=False)
    labels[noisy] = (labels[noisy] - 1 + rng.integers(1, 4, len(noisy))) % 4 + 1
    # Shared ingredients and categories leave room for label ambiguity.
    bases = ["apple", "milk", "oat", "wheat", "rice", "tomato", "cocoa", "maize"]
    processed = ["flavouring", "glucose-syrup", "modified-starch", "dextrose", "whey-protein"]
    additives = ["e330", "e322", "e471", "e412", "e150d", "e951", "e621"]
    countries = ["france", "spain", "germany", "united-states", "italy", "united-kingdom"]
    pnns = ["Beverages", "Sugary snacks", "Cereals and potatoes", "Fat and sauces", "Fruits and vegetables",
            "Milk and dairy products", "Composite foods"]
    rows = []
    for i, group in enumerate(groups):
        base = rng.choice(bases)
        oil = rng.random() < .5
        category = np.array(["raw-foods", "vegetable-oils" if oil else "sugars", "breads", "snacks"])[group - 1]
        ingredients = [base]
        if group == 2:
            ingredients = ["vegetable-oil" if oil else "sugar"]
        elif group >= 3:
            ingredients.extend(rng.choice(["salt", "sugar", "vegetable-oil"], rng.integers(1, 4), replace=False))
        if group == 4 and rng.random() < .85:
            ingredients.extend(rng.choice(processed, rng.integers(1, 5), replace=False))
        added = rng.choice(additives, rng.integers(1, 5), replace=False) if group == 4 and rng.random() < .9 else []
        fat = np.clip(rng.normal(90 if group == 2 and oil else 5 + 2 * group, 6), 0, 100)
        carbs = np.clip(rng.normal(90 if group == 2 and not oil else 8 + 5 * group, 9), 0, 100)
        protein = rng.uniform(0, 1 if group == 2 else 12)
        fiber = rng.uniform(0, 2 if group != 1 else 9)
        salt = rng.uniform(0, 1.6 if group >= 3 else .3)
        p = rng.integers(len(pnns)) if rng.random() < .45 else [4, 3, 2, 1][group - 1]
        first_country = rng.choice(countries, p=[.36, .14, .16, .12, .12, .10])
        country_tags = f"en:{first_country}"
        if rng.random() < .15:
            country_tags += f",en:{rng.choice([c for c in countries if c != first_country])}"
        rows.append({
            "code": f"{1000000000000 + i:013d}", "nova_group": int(labels[i]),
            "product_name": f"{base.title()} product {i}", "brands": f"brand_{rng.integers(400)}",
            "countries_tags": country_tags, "categories_tags": f"en:{category},en:{base}-products",
            "main_category": f"en:{category}", "pnns_groups_1": pnns[p], "pnns_groups_2": f"{pnns[p]} {base}",
            "food_groups_tags": f"en:{base}", "ingredients_text": ", ".join(ingredients).replace("-", " "),
            "ingredients_tags": ",".join(f"en:{tag}" for tag in ingredients),
            "additives_tags": ",".join(f"en:{tag}" for tag in added) or None, "additives_n": float(len(added)),
            "energy_kcal_100g": max(0, 9 * fat + 4 * carbs + 4 * protein + 2 * fiber + rng.normal(0, 20)),
            "fat_100g": fat, "saturated_fat_100g": fat * rng.uniform(.05, .6), "carbohydrates_100g": carbs,
            "sugars_100g": carbs * (rng.uniform(.7, 1) if group == 2 and not oil else rng.uniform(0, .8)),
            "fiber_100g": fiber, "proteins_100g": protein, "salt_100g": salt, "sodium_100g": salt / 2.5,
            "nutriscore_grade": rng.choice(list("abcde")), "completeness": rng.uniform(.25, 1),
            "unique_scans_n": float(rng.poisson(5)),
        })
    df = pd.DataFrame(rows) """ creating the data frame"""
    duplicate_rows = rng.choice(n, round(n * .03), replace=False)
    df.loc[duplicate_rows, "code"] = df.loc[(duplicate_rows + 1) % n, "code"].to_numpy()
    for column in df.columns.difference(["code", "nova_group"]):
        df.loc[rng.random(n) < .20, column] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "fat_100g"] = 150.0
    df.loc[rng.choice(n, 25, replace=False), "sugars_100g"] = -1.0
    path = config.data_path("labelled.parquet")
    with atomic_path(path) as temp:
        df.to_parquet(temp, index=False)
    log("data", f"Wrote {len(df):,} synthetic products to {path}")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
