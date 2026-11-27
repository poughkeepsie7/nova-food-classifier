"""WHAT: Define shared paths, seeds and experiment budgets.
WHY: Every step needs to agree on modes and artifact locations.
INPUTS: NOVA_DATA_DIR. OUTPUTS: Runtime directories.
RUN: Import from a pipeline script.
KEY DECISIONS:
- Synthetic data lives in its own directory, while fast and full share raw data.
"""

import os
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("NOVA_DATA_DIR") or ROOT / "data").expanduser().resolve()
MODELS_DIR, RESULTS_DIR = ROOT / "models", ROOT / "results"
OFF_CSV_URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
CLASS_NAMES = ["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"]
NUTRIENTS = [
    "energy_kcal_100g", "fat_100g", "saturated_fat_100g", "carbohydrates_100g",
    "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g",
]
TAG_COLS = ["countries_tags", "categories_tags", "food_groups_tags", "ingredients_tags", "additives_tags"]
WANTED_COLUMNS = [
    "code", "product_name", "brands", "countries_tags", "categories_tags", "main_category",
    "pnns_groups_1", "pnns_groups_2", "food_groups_tags", "ingredients_text", "ingredients_tags",
    "additives_tags", "additives_n", "nova_group", "energy-kcal_100g", "fat_100g",
    "saturated-fat_100g", "carbohydrates_100g", "sugars_100g", "fiber_100g", "proteins_100g",
    "salt_100g", "sodium_100g", "nutriscore_grade", "completeness", "unique_scans_n",
]
TOPK = {"additives": 150, "ingredients": 300, "categories": 100, "food_groups": 50, "countries": 15}
MIN_TAG_COUNT = 20
GROUPS = ["N", "A", "I", "C", "M"]
MODE_CFG = {
    "smoke": dict(max_rows=5000, tune_rows=2500, cv_folds=2, trial_scale=0.1, gb_rows=2000, analysis_rows=2000),
    "fast": dict(max_rows=30000, tune_rows=12000, cv_folds=3, trial_scale=0.25, gb_rows=10000, analysis_rows=8000),
    "full": dict(max_rows=150000, tune_rows=40000, cv_folds=3, trial_scale=1.0, gb_rows=40000, analysis_rows=20000),
}
N_TRIALS = {
    "decision_tree": 30, "random_forest": 20, "logreg": 10, "pca_logreg": 10,
    "adaboost": 12, "gradient_boosting": 10, "hist_gradient_boosting": 20,
    "xgboost": 25, "lightgbm": 25, "catboost": 15, "tfidf_logreg": 6,
}
MODE = "fast"
for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def set_mode(mode: str) -> None:
    """Select a supported mode and create its output directories."""
    global MODE, MIN_TAG_COUNT
    if mode not in MODE_CFG:
        raise ValueError(f"Unknown NOVA mode: {mode}")
    MODE, MIN_TAG_COUNT = mode, 5 if mode == "smoke" else 20
    mod_dir().mkdir(parents=True, exist_ok=True)
    (res_dir() / "best_params").mkdir(parents=True, exist_ok=True)
    (res_dir() / "tuning").mkdir(parents=True, exist_ok=True)


def cfg() -> dict:
    """Return the current mode's experiment budget."""
    return MODE_CFG[MODE]


def n_trials(model_name: str) -> int:
    """Return the mode-scaled trial count for a named model."""
    return max(2, round(N_TRIALS[model_name] * cfg()["trial_scale"]))


def res_dir() -> Path:
    """Return and create the current mode's results directory."""
    path = RESULTS_DIR / MODE
    path.mkdir(parents=True, exist_ok=True)
    return path


def mod_dir() -> Path:
    """Return and create the current mode's model directory."""
    path = MODELS_DIR / MODE
    path.mkdir(parents=True, exist_ok=True)
    return path


def fig_dir(area: str) -> Path:
    """Return and create the figure directory for an analysis area."""
    path = res_dir() / "figures" / area
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_path(name: str) -> Path:
    """Return a data artifact path, isolating synthetic data in smoke mode."""
    directory = DATA_DIR / "smoke" if MODE == "smoke" else DATA_DIR
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def canonical(col: str) -> str:
    """Convert an OFF header to its canonical Python spelling."""
    return col.replace("-", "_")
