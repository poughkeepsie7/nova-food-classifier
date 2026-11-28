# NOVA group prediction walkthrough

The project follows a product by barcode from the Open Food Facts export to a row in the held-out evaluation. Each model predicts one of the four labels assigned by Open Food Facts.

## How a product moves through the pipeline

1. **Extract the record.** `data_download.py` preserves the barcode as text, keeps `nova_group` only when it is 1 through 4, parses nutrient values and selects a fixed set of allowed columns. `off_parquet.py` converts nested nutrient measurements, translated text and tag arrays into the same columns when the publisher's Parquet export is used.
2. **Validate the measurements.** `data_clean.py` strips blanks and keeps the most complete record for each barcode. It checks ranges, parent-child nutrient values and total mass, fills salt from plausible sodium measurements, and removes explicit NOVA tags. It then normalizes the first listed brand and derives ingredient counts.
3. **Assign a partition.** `split.py` takes a seeded class-stratified sample, then separates it by brand. Its split JSON holds ordered barcode lists. EDA uses snapshot-wide quality counts and plots training distributions. Tag selection and hyperparameter selection use training products.
4. **Build model inputs.** `features.py` learns tag vocabularies, category levels and brand frequencies from training products. The held-out product receives numeric nutrients, ratios, indicators and tag columns in that schema. It also has a separate vector of sparse ingredient character n-grams for the text model.
5. **Fit on grouped folds.** `tune_train.py` scores candidates on train-only brand-grouped folds. `pca_experiment.py` compares linear models with and without PCA and chooses the PCA dimension within training data. Every fitted bundle records its input type, chosen parameters and timed final fit.
6. **Score the held-out product.** `evaluate_test.py` sends the correct input representation to each model and aligns the probabilities to NOVA 1 through NOVA 4. The largest probability determines the predicted class. The evaluator combines predictions across the test products to produce the shared metrics and plots. `metrics.py` handles fixed class order, bootstrap intervals, ordinal errors and calibration.
7. **Investigate results.** `dt_analysis.py` examines train-only depth and pruning curves. `analysis_groups.py`, `analysis_rule.py`, `analysis_explain.py` and `analysis_extra.py` then measure information recovery, apply an approximate marker rule, attribute model scores and assess error patterns and transfer. `run_all.py` collects the summaries and records timings for each stage.

## How the classifiers use a product

| Model | How it scores the same product |
| --- | --- |
| Majority dummy | Assigns the most frequent training class. |
| Stratified dummy | Draws a class from the training class distribution with a fixed seed. |
| Decision tree | Passes median-imputed features down a sequence of threshold tests to a leaf. |
| Random forest | Averages probabilities from a collection of trees trained on randomized samples and features. |
| AdaBoost | Combines shallow decision trees that emphasize previously misclassified training products. |
| sklearn gradient boosting | Adds stagewise trees fitted to loss gradients. The final fit uses a stratified training subset. |
| Histogram gradient boosting | Uses binned split search and a learned path for missing values. |
| XGBoost | Builds regularized histogram trees using gradient and curvature statistics. |
| LightGBM | Uses histogram statistics and grows the leaf with the strongest gain under its leaf constraints. |
| CatBoost | Combines boosted symmetric trees using the common numeric matrix. |
| Logistic regression | Scores median-imputed, standardized features using a regularized linear model. |
| PCA logistic regression | Projects standardized features into the selected principal components and scores those components. |
| TF-IDF logistic regression | Scores the sparse ingredient n-gram vector without the tabular groups. |

## Reading the boosting comparison

AdaBoost changes the weights of the training examples. Classical gradient boosting fits trees to successive loss gradients and searches splits on the input feature values. The histogram variants aggregate candidate thresholds into bins. XGBoost, LightGBM and CatBoost also differ in their growth strategies and regularization. This run uses the same numeric representation, so native category encoding is outside the comparison. Classical gradient boosting fits fewer products in its final training step, which matters when comparing fit times. [Model timings and scores](../nova/results/full/results_table.md)

Compare elapsed training time and prediction latency separately. Many small trees can have a different fit and inference profile from fewer deep trees. Use the held-out per-class scores to understand whether a gain came primarily from common NOVA groups or extended to NOVA 2 and NOVA 3. [Per-class metrics](../nova/results/full/per_class_metrics.csv) · [F1 and latency](../nova/results/full/figures/results/pareto.png)

## One product from the full holdout

`4056489318323` is listed as **Selection Mango-Nektar** with OFF label NOVA 3. The source has 1 labelled record for this barcode. The ingredient text begins “Wasser, 30% Mangomark, Zucker, Zitronensaft aus Zitronensaftkonzentrat, Antioxidationsmittel: Ascorbinsäure.”. Selected cleaned ingredient tags are en:water, en:mango-puree, en:fruit, en:puree, en:mango. The primary brand normalizes to `solevita`. A held-out brand has a training frequency of zero. The cleaned energy is 51.0 kcal per 100 g. The tabular vector has 649 columns, and TF-IDF provides a separate sparse ingredient representation.

| Model                  | Predicted group   |   Top probability | Matches OFF   |
|:-----------------------|:------------------|------------------:|:--------------|
| lightgbm               | NOVA 3            |            0.9967 | Yes           |
| xgboost                | NOVA 3            |            0.9519 | Yes           |
| catboost               | NOVA 3            |            0.9609 | Yes           |
| logreg                 | NOVA 3            |            0.9672 | Yes           |
| hist_gradient_boosting | NOVA 3            |            0.9766 | Yes           |
| pca_logreg             | NOVA 3            |            0.9553 | Yes           |
| gradient_boosting      | NOVA 3            |            0.9740 | Yes           |
| random_forest          | NOVA 3            |            0.8836 | Yes           |
| decision_tree          | NOVA 3            |            0.9457 | Yes           |
| adaboost               | NOVA 3            |            0.2674 | Yes           |
| tfidf_logreg           | NOVA 3            |            0.9283 | Yes           |
| stratified_dummy       | NOVA 4            |            1.0000 | No            |
| majority               | NOVA 4            |            1.0000 | No            |
