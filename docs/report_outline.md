# Topic 1 report outline

Use the course handout as the final authority for required format, length, and
submission rules. This outline follows the report sections supplied by the team.

1. **Exploratory analysis**
   - OFF source, snapshot date, geographic/category scope, and row/column counts.
   - State the license and download date; explain how the community-contributed labels were obtained and their limits.
   - NOVA group counts/proportions and charts from `reports/figures/`.
   - Missingness, numeric summaries, and notable data-quality observations.
2. **Cleaning and preprocessing decisions with reasons**
   - Use the decision log in `docs/cleaning_log.md`; report counts before/after.
   - Explain label eligibility, duplicate handling, malformed values, and missing data.
   - Describe transformations fitted on training data only.
3. **Train/test split design**
   - The assignment handouts do not prescribe a sample size, test fraction, or split method. State the team's chosen sample size, holdout fraction, random seed, and stratification/grouping method, with class counts.
   - The current code uses a 100,000-row uniform sample and an 80/20 stratified holdout (seed 42); these are provisional implementation choices, not assignment rules.
4. **Feature engineering**
   - Define each created feature and why it may be available at prediction time.
   - Explain how text, categories, and numeric fields are encoded or transformed.
5. **Model setup and tuning**
   - Benchmark a tuned Decision Tree, tuned Random Forest, PCA followed by a classifier (compared to the same classifier without PCA), and all prescribed boosting variants: AdaBoost, scikit-learn Gradient Boosting, XGBoost, LightGBM, and CatBoost.
   - List validation strategy, search ranges, selected parameters, and metric. Fit all transformations and tuning on training data only.
6. **Results**
   - For every model, report test accuracy, macro and weighted F1, per-class precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC, training time, and inference time.
   - Include a majority-class baseline. The assignment ranks teams by test macro-F1.
7. **Extra analysis**
   - Select any three of the six activities in the marking scheme and perform them systematically across the implemented models: feature ablation; data/prediction visualization; efficiency; robustness/sensitivity; error analysis; interpretability.
8. **Limitations**
   - Discuss OFF coverage/label quality, selection bias, missingness, class imbalance,
     temporal drift, and limits on generalizing beyond the dataset.

The project marking scheme also requires a functional user interface integrated
with the ML pipeline. Include its role and outputs in the report/deliverables.

Do not fill in results until the matching analysis has been run. Cite and attribute
Open Food Facts according to its reuse terms.
