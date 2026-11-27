"""WHAT: Compare a transparent marker rule with OFF labels and the best model.
WHY: Rule reconstruction shows how much performance can come from recognizable markers.
INPUTS: Test rows, matrices and models. OUTPUTS: Agreements, disagreements and shallow tree rules.
RUN: python analysis_rule.py --mode fast
KEY DECISIONS:
- The approximation abstains when ingredient tags are unavailable.
- Broad E-number ranges approximate marker categories and can overclassify.
"""

import re

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

import config
from evaluate_test import ranked_full_models
from features import load_builder, load_matrices
from metrics import macro_f1
from models import predict_proba
from split import load_split
from utils import cli_parser, log, save_fig, save_table, seed_everything, split_tags, write_summary, write_text
from matplotlib import pyplot as plt

G4 = ("flavour", "flavor", "aroma", "glucose-syrup", "glucose-fructose", "fructose-syrup", "invert-sugar",
      "maltodextrin", "dextrose", "modified-starch", "hydrogenated", "interesterified", "protein-isolate",
      "whey-protein", "soy-protein", "casein", "lactose", "gluten", "hydrolysed", "colour", "color", "emulsifier",
      "sweetener", "thickener", "stabiliser", "stabilizer", "flavour-enhancer", "humectant", "glazing", "carbonating",
      "firming", "bulking", "anti-caking", "foaming")
G3 = ("salt", "sugar", "vegetable-oil", "sunflower-oil", "olive-oil", "rapeseed-oil", "palm-oil", "butter", "vinegar", "honey", "syrup")
C3 = ("cheeses", "canned", "smoked", "cured", "breads", "beers", "wines")
C2 = ("vegetable-oils", "olive-oils", "sugars", "salts", "honeys", "vinegars", "butters")
E_NUMBER = re.compile(r"en:e(\d+)", re.IGNORECASE)
E_RANGES = ((100, 199), (400, 499), (620, 650), (900, 999), (1400, 1499))


def _contains(tags, markers) -> bool:
    """Check whether any marker appears as a substring in a tag."""
    return any(marker in tag.lower() for tag in tags for marker in markers)


def approx_nova_rule(row) -> int | float:
    """Return the highest marker group in an approximation of OFF's NOVA rule."""
    ingredients = split_tags(row.get("ingredients_tags"))
    if not ingredients:
        return np.nan
    additives = [int(match) for tag in split_tags(row.get("additives_tags")) for match in E_NUMBER.findall(tag)]
    if _contains(ingredients, G4) or any(start <= code <= end for code in additives for start, end in E_RANGES):
        return 4
    categories = split_tags(row.get("categories_tags"))
    n = row.get("ingredients_n")
    n = len(ingredients) if pd.isna(n) else n
    if (n >= 2 and _contains(ingredients, G3)) or _contains(categories, C3):
        return 3
    return 2 if n <= 2 and _contains(categories, C2) else 1


def _charts(y, pred, agreement):
    """Save the rule confusion and covered-product agreement plots."""
    counts = confusion_matrix(y, pred, labels=np.arange(4))
    fig, ax = plt.subplots(figsize=(6, 5))
    art = ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(1, counts.max()))
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, str(counts[i, j]), color="white" if counts[i, j] > counts.max() * .6 else "black", ha="center", va="center")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
           xlabel="Approximate rule", ylabel="OFF label")
    fig.colorbar(art, ax=ax, label="Covered products")
    save_fig(fig, "rule", "rule_confusion")
    labels = ["Both wrong", "Model only", "Rule only", "Both right"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, agreement["count"])
    ax.set(ylabel="Covered test products")
    save_fig(fig, "rule", "agreement")


def main(mode: str) -> None:
    """Evaluate the rule and the model, then export disagreements and A+I tree rules."""
    config.set_mode(mode)
    seed_everything()
    m, builder, test = load_matrices(), load_builder(), load_split("test")
    y = m["y_test"]
    rule = test.apply(approx_nova_rule, axis=1).to_numpy(dtype=float) - 1
    covered = np.isfinite(rule)
    rule_pred = rule[covered].astype(int)
    ranking = ranked_full_models(limit=1) if (config.res_dir() / "results_table.csv").exists() else []
    name = ranking[0] if ranking else "lightgbm"
    model = joblib.load(config.mod_dir() / f"{name}.joblib")["model"]
    proba = predict_proba(model, m["X_test"])
    pred = proba.argmax(axis=1)
    right_rule, right_model = rule_pred == y[covered], pred[covered] == y[covered]
    rows = [(r, m, int(((right_rule == r) & (right_model == m)).sum())) for r in (False, True) for m in (False, True)]
    agreement = pd.DataFrame(rows, columns=["rule_correct", "model_correct", "count"])
    save_table(agreement, "rule_vs_model")
    _charts(y[covered], rule_pred, agreement)
    wrong = test.loc[pred != y, ["code", "product_name", "ingredients_n", "additives_tags", "ingredients_text", "pnns_groups_1"]].copy()
    wrong = wrong.assign(true=y[wrong.index] + 1, model_pred=pred[wrong.index] + 1, rule_pred=rule[wrong.index] + 1,
                         model_confidence=proba.max(axis=1)[wrong.index])
    wrong["ingredients_text"] = wrong["ingredients_text"].str.slice(0, 200)
    wrong = wrong[["code", "product_name", "true", "model_pred", "rule_pred", "model_confidence", "ingredients_n",
                   "additives_tags", "ingredients_text", "pnns_groups_1"]]
    save_table(wrong.sample(n=min(40, len(wrong)), random_state=config.SEED), "disagreements_sample")
    mask = builder.group_mask(["A", "I"])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    tree = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=config.SEED)
    tree.fit(imputer.fit_transform(m["X_train"][:, mask]), m["y_train"])
    shallow_f1 = macro_f1(y, tree.predict(imputer.transform(m["X_test"][:, mask])))
    names = np.asarray(builder.feature_names_)[mask].tolist()
    write_text(config.res_dir() / "dt_rules_A_I.txt", export_text(tree, feature_names=names))
    coverage = covered.mean()
    accuracy = right_rule.mean() if covered.any() else np.nan
    rule_f1 = macro_f1(y[covered], rule_pred) if covered.any() else np.nan
    model_only, rule_only = agreement.loc[1, "count"], agreement.loc[2, "count"]
    denominator = int(covered.sum()) or np.nan
    write_summary("rule", [f"- Rule coverage {coverage:.1%}, accuracy {accuracy:.1%}, macro-F1 {rule_f1:.4f} on covered products.",
                           f"- {name} accuracy {(pred == y).mean():.1%} overall.",
                           f"- Among covered products, model alone correct {model_only / denominator:.1%}, rule alone correct {rule_only / denominator:.1%}.",
                           f"- Depth-five additives and ingredients tree macro-F1 {shallow_f1:.4f}."])
    log("rule", f"Rule covered {coverage:.1%} of test products")


if __name__ == "__main__":
    main(cli_parser(__doc__.splitlines()[0]).parse_args().mode)
