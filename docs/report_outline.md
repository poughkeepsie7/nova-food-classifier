# Topic 1 report outline

This outline describes the submitted `nova/` experiment. The course instructor confirmed a five-student team. See [the final report](NOVA_report.md) and [submission artifacts](../submission/README.md).

1. **Exploratory analysis**
   - OFF source, snapshot date, geographic/category scope, and row/column counts.
   - State the license and download date; explain how the community-contributed labels were obtained and their limits.
   - NOVA class proportions and charts from `submission/full/figures/eda/`.
   - Missingness, numeric summaries, and notable data-quality observations.
2. **Cleaning and preprocessing decisions with reasons**
   - Use `submission/full/cleaning_log.csv` for the final cleaning counts and `nova/data_clean.py` for the implemented checks.
   - Explain label eligibility, duplicate handling, malformed values, and missing data.
   - Describe transformations fitted on training data only.
3. **Train/test split design**
   - The assignment handouts do not prescribe a sample size, test fraction, or split method. State the team's chosen sample size, holdout fraction, random seed, and stratification/grouping method, with class counts.
   - The full benchmark uses a stratified sample of 150,000 products and keeps normalized brand groups disjoint between the 120,000 training and 30,000 test products (seed 42). The 100,000-row random split belongs to the historical `src/topic1/` experiment.
4. **Feature engineering**
   - Define each created feature and why it may be available at prediction time.
   - Explain how text, categories, and numeric fields are encoded or transformed.
5. **Model setup and tuning**
   - Benchmark a tuned Decision Tree, tuned Random Forest, PCA followed by a classifier (compared to the same classifier without PCA), and all prescribed boosting variants: AdaBoost, scikit-learn Gradient Boosting, XGBoost, LightGBM, and CatBoost.
   - List validation strategy, search ranges, selected parameters, and metric. Document which representations were fitted on the full training partition before grouped CV and which transformations were fitted per fold.
6. **Results**
   - For every model, report test accuracy, macro and weighted F1, per-class precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC, training time, and inference time.
   - Include a majority-class baseline. The assignment ranks teams by test macro-F1.
7. **Extra analysis**
   - The selected activities are B. Data and Prediction Visualization, C. Model Efficiency, and E. Error Analysis. Use the comparisons across all 13 saved models. Include the LightGBM feature ablations and explanations as supplementary findings.
8. **Limitations**
   - Discuss OFF coverage/label quality, selection bias, missingness, class imbalance,
     temporal drift, and limits on generalizing beyond the dataset.

The project marking scheme also requires a functional user interface integrated
with the ML pipeline. Include its role and outputs in the report/deliverables.

Do not fill in results until the matching analysis has been run. Cite and attribute
Open Food Facts according to its reuse terms.
