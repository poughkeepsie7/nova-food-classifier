# NOVA food classifier study guide

Start with a product label and ask what you can predict from it. This guide builds the project one idea at a time, from a single record to 13 trained models, then shows how to verify the results in the code and saved outputs.

**Contents.** [The prediction problem](#start-with-one-product) · [Data and cleaning](#make-a-dataset-we-can-use) · [A fair test](#give-the-model-a-fair-test) · [Features and text](#turn-package-information-into-numbers) · [How models learn](#learn-from-labelled-examples) · [Tuning, PCA, and pruning](#choose-settings-using-training-data) · [Metrics and results](#measure-what-the-model-got-right) · [Diagnostic experiments](#run-experiments-that-explain-the-score) · [A real prediction](#follow-one-real-prediction) · [Code map](#find-the-code-and-outputs) · [Run and inspect](#read-or-run-the-pipeline) · [Limits](#decide-what-the-results-support) · [Practice](#try-the-ideas-yourself)

## Start with one product

Imagine you have a bottle of mango nectar. The package lists ingredients and nutrient values. Open Food Facts (OFF), a crowdsourced product database, also records a processing group for it. Hide that group and ask **how much of it can we recover from the information still visible?** That is the central question of this project.

A **record** is one product row. Its available fields are the raw **inputs**. The recorded processing group is the **label** or **target**. Training gives a program many examples of inputs paired with labels so it can learn to predict the label of another product. This is **supervised learning**. There are four possible outputs, so the task is **multiclass classification**. A barcode identifies a row for auditing and joining data.

NOVA groups foods by the nature, extent, and purpose of their processing. These examples illustrate the four groups. Classifying a particular product can require its actual formulation.

| Group | Meaning | Illustrative example |
| --- | --- | --- |
| NOVA 1 | Unprocessed or minimally processed foods | Plain frozen vegetables |
| NOVA 2 | Processed culinary ingredients | Cooking oil, sugar, or salt |
| NOVA 3 | Processed foods | Vegetables preserved with salt |
| NOVA 4 | Ultra-processed foods | A soft drink formulated with flavorings and sweeteners |

[Explanation of the NOVA framework by its authors](https://pmc.ncbi.nlm.nih.gov/articles/PMC10260459/)

There are two questions to keep separate as you study the project. **Prediction** asks how well a model recovers OFF’s recorded group on products from held-out brands. **Explanation** asks which kinds of package information make recovery possible. OFF derives its labels partly from ingredient, additive, and category markers. A model that uses those fields can therefore learn patterns close to the labeling process itself. The project uses comparisons with restricted inputs to measure that relationship. [OFF schema and NOVA markers](https://openfoodfacts.github.io/documentation/docs/Product-Opener/schemas/schemas/product_extended/)

### The whole project as a chain

```text
OFF product export
    ↓ keep labelled rows and clean their fields
Clean products
    ↓ reserve brands for a final test
Training rows                     Test rows
    ↓ learn the feature schema        ↓ apply the same schema
Training vectors                  Test vectors
    ↓ compare settings and fit        ↓ predict, then score
Fitted models ──────────────────→ Held-out results
                                      ↓ restrict inputs, inspect errors, test transfer
                                  Diagnostic experiments
```

Each arrow is a stage in the code. Its saved output is the next stage’s input. That makes it possible to inspect the experiment at any step. The file map later in this guide links every stage to its implementation.

## Make a dataset we can use

### A package field becomes a typed value

Raw databases need a **schema**, meaning an agreement about which columns exist and what each one represents. Barcodes are text because leading zeroes can matter. Nutrients are numeric per-100 g measurements. Ingredient lists can appear as translated text, while ingredient tags are standardized identifiers such as `en:mango`. A tag list can include both a specific ingredient and its taxonomy parent, such as `en:mango` and `en:fruit`.

The full study started with a publisher snapshot containing **4,807,583** products. It kept **1,120,043** records with NOVA labels 1–4. The requested CSV endpoint returned HTTP 403, so the real-data runs used the same checksum-verified official Parquet revision. **Parquet** stores typed columns compactly. `off_parquet.py` turns its nested records into the project’s canonical columns, using the product’s primary language for text when available, then English, then another available text value. The source lacks `main_category` and both PNNS fields. Its category and food-group tags remain usable. [Dataset card](../nova/data/DATASET_CARD.md) · [Pinned export](https://huggingface.co/datasets/openfoodfacts/product-database/resolve/e49264ae39d1fb35f7abbc4915dbe715af06345b/food.parquet)

### Why a missing value differs from zero

If the label reports 0 g of sugar, the field gives a measurement. If sugar is absent, the project represents it as missing. Replacing missing amounts with zero during cleaning would turn unknowns into false measurements. Where a model needs a number, a later **imputer** supplies a fitted training statistic, usually the median. A separate indicator can preserve the fact that the value was missing.

| Cleaning step | Worked intuition and actual behavior |
| --- | --- |
| Trim and validate identifiers | A blank barcode cannot anchor a split or a join. Two rows with the same barcode may describe the same product. Keep the most complete row and use source order to break a tie. The cleaned snapshot retained 1,120,022 rows after resolving 21 duplicates. |
| Check nutrient units and ranges | `−3 g` fat or `110 g` sugar per 100 g becomes missing. Energy is measured in kcal per 100 g and uses an upper bound of 900. |
| Check parts and totals | Sugar above total carbohydrate and saturated fat above total fat trigger clearing of the affected part. If at least three selected mass fields are present and their sum exceeds 105 g, their values are cleared together. |
| Recover salt and flag large energy discrepancies | Fill missing salt with `2.5 × sodium` when plausible. Approximate energy as `9 × fat + 4 × carbohydrate + 4 × protein + 2 × fiber`. A discrepancy above 50% of reported energy, with a small denominator floor, becomes a flag. Missing fiber is treated as zero for that estimate. |
| Protect the prediction question | Keep an allowlist of fields, use `nova_group` as the target, and remove explicit NOVA and ultra-processed tags. The model can still learn indirect clues from allowed features. |
| Create stable categories and counts | Normalize the first listed brand to lowercase trimmed text. Give each product with no usable brand a barcode-specific group. Infer missing ingredient and additive counts where tag lists are available. |

Several checks may affect the same row, so the counts in the audit need not add up to the number of products. [Cleaning code](../nova/data_clean.py) · [Cleaning audit](../nova/results/full/cleaning_log.csv)

### Look at the data before fitting a model

**Exploratory data analysis**, or EDA, means using counts and plots to learn what an input table looks like. Here it answers three practical questions.

1. **Which labels are common?** NOVA 4 makes up about 64% of training rows and NOVA 2 about 6%. A model can get many products right just by guessing NOVA 4. That is why later sections measure performance for each class.
2. **What is missing, and for whom?** A chart can show how reporting differs across classes. Missingness can carry information about how products are entered in OFF, even when it tells us little about the food itself.
3. **Which features are unusually associated with a label?** If a tag appears in 10% of one class and 2% overall, its **lift** for that class is `10% / 2% = 5`. Check the supporting counts alongside lift. The project also screens individual features with small class-balanced trees on training data. No single feature reached its 0.85 macro-F1 flag threshold. Several features together can still encode the target closely.

[EDA summary](../nova/results/full/summary_eda.md) · [Missingness plot](../nova/results/full/figures/eda/missingness_by_class.png) · [Tag lift](../nova/results/full/tag_lift.csv) · [Single-feature screen](../nova/results/full/leakage_scan.csv)

## Give the model a fair test

### Why random rows can be too easy

Suppose one brand sells nearly identical drinks in two bottle sizes. If one size lands in training and the other in test, the model may benefit from seeing a very similar product. This project puts all rows sharing the same normalized brand on one side of a split. A **group** is the set of products with that key. **Stratification** keeps the relative number of products in each class roughly similar across partitions. These are separate goals. Grouping controls which records can share a partition. Stratification controls the label mix as far as grouping permits.

The code first takes a seeded, class-stratified sample. It then creates five brand-grouped folds and uses the first fold as the fixed test set. Checks ensure that normalized brands and barcodes do not cross the boundary. The saved split JSON contains the ordered barcode lists, so reloading test rows later gives the same order as the test-label array. [Grouped split algorithm](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) · [Split implementation](../nova/split.py)

| Group | Full training | Full test |
| --- | ---: | ---: |
| NOVA 1 | 14,261 | 3,566 |
| NOVA 2 | 7,019 | 1,755 |
| NOVA 3 | 21,908 | 5,476 |
| NOVA 4 | 76,812 | 19,203 |
| **Total** | **120,000** | **30,000** |

[Saved split counts](../nova/results/full/split_summary.csv)

### Fit, validation, and final test do different jobs

- **Fit.** Learn a rule or parameters from labelled rows.
- **Validate.** Try settings on rows outside that candidate’s fit so you can choose settings that work on unseen examples.
- **Test.** After choosing settings and making the final fit, measure the predictions on the fixed holdout.

The project uses **cross-validation** to rotate the validation job among several pieces of training data. In `full`, there are three brand-grouped folds in a 40,000-product tuning sample. Fit a candidate on two folds, score it on the third, repeat for the other two choices, then average the three scores. The final test products stay outside all these fits and settings choices. This three-fold procedure is distinct from the five-way partition used to construct the one fixed holdout.

### What information can cross a boundary?

**Leakage** occurs when information that would be unavailable for a fair prediction influences inputs, fitting, or evaluation. Copying the target into a feature is the simplest example. Learning a vocabulary from final test rows would also reveal information about that holdout. The runner fits tabular vocabularies and the text vectorizer on the training partition and applies the learned schema to test rows.

There is a finer point inside cross-validation. The prebuilt vocabulary, brand frequencies, and TF-IDF weights came from the entire training partition, including rows later used as CV validation folds. Those folds therefore help define the representation. In contrast, the median imputer, scaler, PCA, and estimator inside a model pipeline are refitted for each fold. The final holdout contributes neither fitted vocabularies nor model training data. This difference matters when interpreting CV scores. [Feature builder](../nova/features.py) · [CV loop](../nova/tune_train.py) · [Linear pipelines](../nova/pca_experiment.py)

## Turn package information into numbers

### A feature vector is a fixed-order description

Models need the same list of fields for every product. Suppose a tiny ingredient vocabulary in column order is `water`, `apple`, `mango`. A product containing water and mango becomes `[1, 0, 1]`. Several positions can be on at once, so this is **multi-hot** encoding. A single category with three choices would use **one-hot** encoding because exactly one position is on. The real builder chooses vocabulary entries by training frequency and preserves their order. An unseen ingredient leaves the learned indicator columns untouched. Known, missing, and unseen PNNS values get appropriate reserved positions when those fields are used.

The full tabular input is a **matrix** with one row per product and one column per feature. It has 649 columns. Giving each column a feature group makes it easy to repeat the same model fit while exposing only selected groups.

| Group | Columns | What is encoded |
| --- | ---: | --- |
| Nutrition (`N`) | 22 | Eight per-100 g measurements, four ratios, one energy-consistency flag, eight missing indicators, and the number of missing nutrients |
| Additives (`A`) | 151 | One count and up to 150 additive-tag indicators |
| Ingredients (`I`) | 302 | Ingredient count, whether text is available, and up to 300 ingredient-tag indicators |
| Category (`C`) | 154 | Category and food-group tags plus reserved buckets for the PNNS fields |
| Metadata (`M`) | 20 | Country count and indicators, training brand frequency, completeness, scan count, and product-name availability |

Ratios such as `sugar / carbohydrate` describe the portion of a nutrient total. Zero or invalid denominators yield missing values. Brand frequency and scan count use `log1p(x) = ln(1 + x)`, which compresses large counts while keeping zero defined. An unseen or unbranded product has brand frequency zero. The predictor matrix uses selected numeric fields and indicators. Barcodes are join keys, and `nova_group` is stored separately as the label. [Encoding code](../nova/features.py) · [All feature names](../nova/results/full/feature_list.csv)

### How a line of ingredients becomes a second matrix

A **character n-gram** is a short sequence of characters. For instance, `mango` contains the three-character pieces `man`, `ang`, and `ngo`. A vectorizer can learn useful fragments shared across longer words and spelling variants. The project lowercases ingredient text, generates fragments of lengths 3–5 within word boundaries, and allows up to 50,000 columns in the full text vocabulary. A fragment must appear in at least five training products in this run. An empty ingredient list gets an all-zero text vector.

Two questions determine a fragment’s weight. **Term frequency** asks how often it appears in this product’s ingredient text. **Inverse document frequency**, or IDF, gives more weight to pieces that are uncommon across training texts. The implementation uses `1 + ln(tf)` for a fragment’s positive count and a smoothed IDF of `1 + ln((1 + N) / (1 + df))`, where `N` is the number of training texts and `df` the number containing the fragment. If a fragment occurs in only one of four training texts, its IDF is about 1.92. A fragment present in all four has IDF 1. The product’s weights are multiplied by IDF and then rescaled to unit L2 length where the vector is nonzero.

Each ingredient list activates only a small share of the available fragments. A **sparse matrix** saves the positions and values of its nonzero entries. This makes training a text-only classifier practical. The tabular ingredient group uses curated tags and counts. The TF-IDF model uses raw text fragments and is evaluated separately. [scikit-learn’s text feature extraction guide](https://scikit-learn.org/stable/modules/feature_extraction.html)

## Learn from labelled examples

### Start with a rule that learns almost nothing

If all you knew was that NOVA 4 is the most common group, you could predict it for every product. The **majority baseline** does exactly that. A **stratified dummy** draws classes in proportion to their training frequencies. These rules show what can happen when a prediction uses class prevalence alone. An informative classifier must use the contents of each product’s input vector.

### Learn what to ask, or how much to add

**Decision tree.** Think of a yes-or-no question such as “is the count of ingredient tags greater than 4?” The two answers put rows in two child groups. If those groups contain a clearer mix of labels, the split was useful. **Gini impurity** quantifies the mix as `1 − sum(p_k²)`, where `p_k` is the fraction of the node in class `k`. A node with two equally common classes has Gini 0.5. A pure node has Gini zero. Entropy is another way to quantify the mix. A tree keeps picking splits until it reaches its limits. A leaf supplies the class scores, based on the examples that reach it.

**Random forest.** One tree can depend heavily on which examples it saw. Build many trees using resampled products and randomized feature choices, then average them. This is a type of **bagging**. Different trees can make different errors, and averaging can reduce sensitivity to individual fits.

**Boosting.** Build the model in stages. Each new learner helps with errors left by the preceding learners. AdaBoost adjusts example weights to focus more on prior mistakes. A gradient booster adjusts class scores in the direction that reduces a loss. With multiclass log loss, the negative gradient for a class is related to `class indicator − predicted probability`. If the true class currently has probability 0.25, its negative gradient is 0.75. A new tree approximates useful score corrections and a learning rate controls the size of the update. Histogram implementations bin values so split search can work with sums within bins.

**Logistic regression.** Give each class a linear score, `z_k = w_k · x + b_k`. The weights tell the model how the input features change its score. Softmax turns the scores into probabilities proportional to `exp(z_k)`. With two illustrative scores of `ln(3)` and `0`, the corresponding unnormalized values are 3 and 1, so the probabilities are 0.75 and 0.25. **Log loss** penalizes a low probability for the correct label through `−ln(p_recorded)`. **Regularization** restrains the weights. The sparse text version uses SAGA, a stochastic optimizer that uses past gradient information to reduce the variability of updates.

[Tree guide](https://scikit-learn.org/stable/modules/tree.html) · [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) · [Logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

### Match the ideas to the 13 model bundles

| Bundle | What this run trains |
| --- | --- |
| `majority` | One repeated prediction using the training majority class |
| `stratified_dummy` | Seeded class draws from the training frequencies |
| `decision_tree` | One threshold tree with limits on depth, leaf size, and pruning |
| `random_forest` | An average of many randomized trees |
| `adaboost` | Shallow trees fitted with changing example weights |
| `gradient_boosting` | Classical stagewise gradient trees, using 40,000 products for the final full-mode fit |
| `hist_gradient_boosting` | Stagewise gradient trees with binned split search and native missing-value support |
| `xgboost` | Regularized histogram trees using gradient and curvature statistics for split gain |
| `lightgbm` | Histogram trees that expand the leaf offering the greatest gain. Its winning fit used 695 trees and a 19-leaf limit. |
| `catboost` | Boosted symmetric trees on the shared numeric inputs. Each level uses a common split within a tree. |
| `logreg` | Regularized class scores on standardized tabular inputs |
| `pca_logreg` | Regularized class scores after projecting those inputs into principal components |
| `tfidf_logreg` | Regularized class scores from sparse ingredient-text weights |

The tree, forest, AdaBoost, and classical gradient boosting pipelines use median imputation. The histogram-based boosters in this comparison can handle missing numeric inputs internally. The tabular classifiers receive numeric features even if their libraries also support categorical inputs. Balanced candidates can give examples from rarer classes more weight. The goal is to make those examples count more during fitting. [Model factory and search spaces](../nova/models.py) · [LightGBM growth strategy](https://lightgbm.readthedocs.io/en/latest/Features.html) · [Selected settings](../nova/results/full/summary_tune_train.md)

## Choose settings using training data

### A learned weight differs from a setting you choose

A **parameter** is learned from examples, such as the weight on an ingredient feature in logistic regression. A **hyperparameter** controls the fitting process, such as maximum tree depth or regularization strength. If a tree can grow without restraint, it may fit very specific training patterns. If it is extremely shallow, it may miss useful interactions. Validation helps choose between these possibilities.

Optuna runs **trials**. One trial proposes a configuration, fits it within the grouped training folds, and scores the validation predictions. After an initial set of trials, the seeded TPE sampler favors settings associated with stronger earlier scores. This experiment maximizes mean macro-F1. Settings such as number of trees, learning rate, and tree complexity vary by family. For logistic regression, smaller `C` gives stronger regularization. After tuning, the selected configuration is fitted to the full training partition for most models. The classical gradient booster uses a smaller final sample to control cost. [Optuna sampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) · [Trial CSVs](../nova/results/full/tuning/) · [Best parameter files](../nova/results/full/best_params/)

### PCA compresses columns into directions

Imagine a cloud of points where two numeric features usually increase together. A direction drawn through the long axis of the cloud summarizes much of the variation. Each point can be described by how far along that direction it lies. **Principal component analysis** (PCA) generalizes this to many columns. The first direction captures the greatest variance, and later directions capture more variance while perpendicular to the earlier ones. The **loadings** are the feature weights in a direction. Before doing this, the project imputes the inputs and standardizes them using training means and standard deviations. This keeps units such as kcal and tag counts from dominating just because of their scales.

Variance explained measures how much of the input’s variation survives the projection. The tuning sweep separately measures how well a classifier uses the projected features. This run chose **388 components**, also the dimension associated with 95% cumulative variance. On the fixed test set, ordinary tabular logistic regression reached **0.9874** macro-F1 and PCA logistic regression reached **0.9834**. For this model and representation, retaining most variance still left a small predictive gap. [PCA implementation](../nova/pca_experiment.py) · [PCA summary](../nova/results/full/summary_pca.md)

![PCA component sweep showing grouped validation macro-F1 as the number of retained directions changes](../nova/results/full/figures/pca/f1_vs_components.png)

### Pruning trades rule complexity for simplicity

A depth limit restricts how far a tree can grow. **Pruning** can cut back a fitted tree by penalizing each extra leaf. The larger the cost-complexity penalty `ccp_alpha`, the more a new leaf must improve the fit to justify itself. The decision-tree analysis measures validation performance and leaf count for different settings. The one-standard-error rule chooses the simpler eligible tree when its mean CV score is close to the best by that rule. A separate depth-three tree was exported so you can read an example of the decision rules. [Tree diagnostics](../nova/results/full/summary_dt.md) · [Exported rules](../nova/results/full/dt_rules_depth3.txt)

## Measure what the model got right

### Count mistakes before averaging them

Imagine eight test rows with labels `1, 1, 2, 3, 4, 4, 4, 4`. Predict NOVA 4 on all of them. Four guesses are correct, so **accuracy** is `4 / 8 = 50%`. For NOVA 4, **precision** asks “among the eight NOVA 4 predictions, how many were right?” It is `4 / 8 = 0.5`. **Recall** asks “among the four actual NOVA 4 products, how many were found?” It is `4 / 4 = 1.0`. F1 combines them as `2 × precision × recall / (precision + recall)`, about 0.667 for NOVA 4. The other classes have zero F1, so **macro-F1** is about `0.667 / 4 = 0.167`. This is why accuracy can look much better than macro-F1 for a majority guesser.

Now keep the same eight rows. Suppose you correctly flag three NOVA 4 products and incorrectly flag two products from the other groups. Precision is `3 / 5 = 0.60`, recall is `3 / 4 = 0.75`, and NOVA 4 F1 is about 0.667. The numerator is the same for precision and recall. What changes is which group of rows you divide by.

A **confusion matrix** makes the counts visible. In this project, rows are recorded groups and columns are predicted groups. For the real LightGBM result, the NOVA 2 diagonal cell is 1,735. The NOVA 2 row totals 1,755, so recall is `1,735 / 1,755 = 0.9886`. The predicted NOVA 2 column totals 1,747, so precision is `1,735 / 1,747 = 0.9931`. Its NOVA 2 F1 is about 0.9909. [LightGBM confusion counts](../nova/results/full/confusion_lightgbm.csv)

![LightGBM confusion matrix as raw counts and as fractions of each recorded group](../nova/results/full/figures/confusion/lightgbm.png)

### Different metrics answer different questions

| Question | Measure and interpretation |
| --- | --- |
| How well does the model serve each class? | **Macro-F1** averages class F1 equally. **Weighted F1** weights each class by its number of test examples. Per-class scores reveal where the averages come from. |
| How well does it rank products for a given class? | **One-vs-rest ROC-AUC** treats one class as positive, traces true-positive versus false-positive rate as a threshold moves, and reports area under the curve. **NOVA 4 recall at 95% precision** asks how many NOVA 4 products can be retrieved at a sufficiently precise threshold on this test set. |
| How far apart are the errors? | **Ordinal MAE** averages absolute group distance. A 1-to-4 error has distance 3. The **severe-error rate** counts distances of at least 2. **Quadratic weighted kappa** compares agreement with chance and gives larger distances heavier penalties. |
| Can a probability be read as confidence? | **Expected calibration error** (ECE) compares average top-class confidence with observed correctness within 15 confidence bins. If a bin averages 80% confidence and only 70% of its predictions are right, its gap is 0.10. ECE weights each gap by the number of products in the bin. |
| How much can the score vary across resampled rows? | **Bootstrap** draws test rows with replacement and recomputes the score. For example, four draws can be rows 3, 1, 3, and 2. The main table uses 1,000 draws and takes the 2.5th and 97.5th percentiles. The paired bootstrap uses identical row draws for the two models. |

Model probabilities are aligned to indices 0–3 in the saved arrays. The prediction is the index with the highest probability, and the report displays it as NOVA 1–4. Inference time is the median of three probability prediction calls on prepared inputs, scaled to 1,000 rows. Fit time measures the final fit. Trial searches and text-vector construction have their own costs. [Metric definitions in code](../nova/metrics.py) · [Evaluation loop](../nova/evaluate_test.py)

### What happened in the full run

| Model | Test macro-F1 | Test accuracy | Inference ms / 1,000 |
| --- | ---: | ---: | ---: |
| LightGBM | 0.9911 | 99.33% | 30.66 |
| XGBoost | 0.9901 | 99.26% | 12.24 |
| CatBoost | 0.9875 | 99.08% | 1.71 |
| Logistic regression | 0.9874 | 99.16% | 6.39 |
| Histogram gradient boosting | 0.9843 | 98.93% | 21.96 |
| PCA logistic regression | 0.9834 | 98.93% | 6.90 |
| Classical gradient boosting | 0.9828 | 98.75% | 79.83 |
| Random forest | 0.9710 | 97.60% | 12.55 |
| Decision tree | 0.9672 | 97.34% | 3.05 |
| AdaBoost | 0.9453 | 95.06% | 23.34 |
| TF-IDF logistic regression | 0.9061 | 94.26% | 1.01 |
| Stratified dummy | 0.2529 | 46.32% | 0.06 |
| Majority dummy | 0.1951 | 64.01% | 0.01 |

LightGBM led at **0.9911 macro-F1**, with a 95% product-bootstrap interval of **0.9896–0.9925**. The mean paired difference over XGBoost was about **0.0010**, positive in **99.4%** of the paired resamples. This is a small advantage with a consistent sign under these resamples. It describes the available test products. The Pareto plot helps compare speed and score when prediction latency is a constraint. [Full table](../nova/results/full/results_table.csv) · [Per-class metrics](../nova/results/full/per_class_metrics.csv) · [Evaluation summary](../nova/results/full/summary_evaluate.md) · [F1 versus latency](../nova/results/full/figures/results/pareto.png)

## Run experiments that explain the score

### Start by taking information away

A high overall score says the combined inputs are useful. To find out which ones matter, change **what the model can see**, refit it, and score on the same test set. This is a **feature ablation**. The project fits the same LightGBM family with its selected settings on individual information groups, growing combinations, and all groups except one. A standalone score tells you what a group can recover by itself. A leave-one-group-out score shows what is lost when the other groups remain available.

| Input alone | Macro-F1 | Share of all-groups gain recovered (LRR) |
| --- | ---: | ---: |
| Nutrition | 0.6237 | 53.8% |
| Additives | 0.3631 | 21.1% |
| Ingredients | 0.9256 | 91.8% |
| Category | 0.6975 | 63.1% |
| Metadata | 0.3127 | 14.8% |

The **label recoverability ratio** (LRR) starts at the majority baseline. For ingredients, the gain is roughly `0.9256 − 0.1951 = 0.7305`. All five groups gain `0.9911 − 0.1951 = 0.7960`. Dividing `0.7305 / 0.7960` gives about 91.8%. This explains why the percentage in the table differs from the raw macro-F1.

Two groups can provide overlapping clues, so a group’s gain depends on which other groups are already available. With just groups A and B, group A’s **Shapley** contribution averages the gain from adding A first and the gain from adding A after B. The same principle extends to all five groups. The project enumerates 32 subsets, using a common 40,000-row tuning sample and 200-tree fits. The empty subset is the majority baseline. Ingredients had the largest contribution, **+0.3467 macro-F1**, and the five contributions sum to about 0.7915 for that separate experiment. [Ablation scores](../nova/results/full/group_ablation.csv) · [Group Shapley scores](../nova/results/full/group_shapley.csv)

![Held-out macro-F1 for each information group, with the majority baseline marked](../nova/results/full/figures/groups/single_groups.png)

### Ask how a rule or a fitted model makes a decision

- **Approximate marker rule.** Instead of learning thresholds, hand-write decisions using recognizable ingredient and additive patterns. The project checks group-4 markers first, then simpler rules for lower groups. It abstains when ingredient tags are missing. It covered 94.9% of test products and reached 0.6947 macro-F1 on the rows it covered. A fitted depth-five tree using ingredients and additives reached 0.8211 macro-F1. Broad rule matches and missing tags can explain part of the difference. [Rule analysis](../nova/results/full/summary_rule.md) · [Disagreement sample](../nova/results/full/disagreements_sample.csv)
- **TreeSHAP.** Pick a product and a class. Ask how the features contribute to the fitted tree model’s raw score relative to a reference value. A positive attribution raises that class’s score under the explainer and a negative one lowers it. The study summarizes absolute magnitudes across up to 3,000 test products. These are explanations of one fitted model. The group Shapley experiment above uses refitted models and explains gains in test macro-F1. [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [Grouped SHAP plot](../nova/results/full/figures/shap/group_importance.png)
- **Permutation importance.** Shuffle one feature’s values across test rows, breaking the match between each row and that feature while keeping the fitted model fixed. Measure how much macro-F1 changes. Correlated inputs can substitute for each other, so a small drop does not establish that an input is irrelevant. On the top 30 SHAP-ranked features, the two importance ranks had Spearman correlation 0.787. [Permutation table](../nova/results/full/permutation_importance.csv)
- **Errors by subgroup.** Audit individual mistakes and check rates across country, ingredient availability, counts, and completeness. The biggest directional confusion for LightGBM was NOVA 4 predicted as NOVA 3, with 113 products. Compare subgroup rates together with their sample sizes. The PNNS slice here reflects a missing field in the publisher schema. [Error plots](../nova/results/full/figures/errors/) · [Confident errors](../nova/results/full/confident_errors.csv)

### Change the evaluation question deliberately

| Question | How the diagnostic works | What happened |
| --- | --- | --- |
| Could some recorded labels deserve review? | Predict training rows using models fitted on other grouped folds. **Cleanlab** uses those out-of-fold probabilities to flag suspicious labels. Retrain after excluding the flagged training rows, then compare on the fixed test. | It flagged 121 of 40,000 tuning products. Both test macro-F1 scores round to 0.9911. A flag is a review lead and can arise from model error or ambiguous data. |
| Can a second procedure make probabilities more reliable? | Hold out 24,000 rows from training for calibration. Fit the base model on the remaining training rows. Learn a monotonic mapping of scores to probabilities with **isotonic calibration**, and evaluate both versions on the final test. | ECE rose from 0.0031 to 0.0142, and macro-F1 moved from 0.9910 to 0.9904 in this diagnostic. Calibration can worsen when the original model is already well calibrated on this sample. |
| Do classes occupy different neighborhoods in feature space? | Reduce one sampled view to two coordinates per product using **UMAP**. The full-feature view first uses truncated SVD to compress inputs. Then use the labels of nearby points in that fitted map to score a 15-nearest-neighbor rule by CV. | Accuracy was 0.6791 for nutrition and 0.7831 for all features. The map was fitted to the plotted sample, so the result describes local separation within that view. |
| What does more training data buy? | Fit the same model family on increasing stratified fractions of training rows using a fixed feature schema. Score each on the same test set. This is a **learning curve**. | LightGBM rose from 0.9722 macro-F1 with 5% of training rows to 0.9911 with all rows. |
| What if brands are allowed to cross the split? | Repartition the same pool with an ordinary stratified split. Fit a fresh feature builder and LightGBM. | Macro-F1 was 0.9914 on that split and 0.9911 with grouped brands. The random split shared 6,647 brands. The difference is small and compares two different test partitions. |
| How well does a model transfer outside one country group? | Fit using products with France as their first country tag and compare the French and known non-French subsets of the brand-disjoint test. The first tag is a grouping convention. | The France-trained model reached 0.9908 macro-F1 for France and 0.9794 for non-France. Differences in product mix or information availability could contribute. |

[Diagnostic summary](../nova/results/full/summary_extra.md) · [Label audit](../nova/results/full/label_issues_summary.csv) · [Reliability plot](../nova/results/full/figures/extra/reliability.png) · [Cleanlab method](https://docs.cleanlab.ai/stable/cleanlab/filter.html) · [UMAP guide](https://umap-learn.readthedocs.io/en/latest/parameters.html)

![Learning curves showing how held-out macro-F1 changes as the number of training products increases](../nova/results/full/figures/extra/learning_curves.png)

## Follow one real prediction

Return to the bottle from the opening. The full holdout contains barcode `4056489318323`, **Selection Mango-Nektar**, with OFF label NOVA 3. It gives us a concrete way to check how a record becomes a prediction.

1. **Extract the row.** The source supplies a barcode, German ingredient text, nested nutrient values, and taxonomy tags. The label is saved for scoring.
2. **Clean and group it.** Cleaned energy is 51 kcal per 100 g. Its normalized brand is `solevita`, and tags include `en:water`, `en:mango-puree`, and `en:mango`. There can be more than one tag for related concepts.
3. **Find the test index.** The saved test barcode order locates this product and its label. The held-out brand has a training frequency of zero in its metadata feature.
4. **Apply the training schema.** The tabular builder creates a numeric row with 649 positions. The text vectorizer can separately encode the German text as sparse character-fragment weights.
5. **Predict, then look up the answer.** LightGBM assigns this row’s highest class probability to NOVA 3, about 0.9967. The majority dummy picks NOVA 4. Comparing predictions with the stored label produces one correct result and one error. The evaluation repeats this for every held-out product.

[See the actual predictions for this product from all thirteen models](NOVA_walkthrough.md#one-product-from-the-full-holdout)

## Find the code and outputs

Read [`nova/run_all.py`](../nova/run_all.py) first if you want the sequence. If you are checking a claim, start from the saved result and move backward to the script that produced it. The file links below let you do either.

| Source file | What to look for |
| --- | --- |
| [`nova/run_all.py`](../nova/run_all.py) | `STEPS` and dependency markers. Runs the stages in order, checks cached outputs, and aggregates results. |
| [`nova/config.py`](../nova/config.py) | `MODE_CFG`, `N_TRIALS`, data paths, group codes, and seed 42. |
| [`nova/utils.py`](../nova/utils.py) | Sampling helpers, artifact writers, timing, and atomic writes. |
| [`nova/requirements.txt`](../nova/requirements.txt) | The libraries for the main experiment, including scikit-learn, Arrow, boosters, Optuna, SHAP, cleanlab, and UMAP. |
| [`nova/synthetic.py`](../nova/synthetic.py) | Synthetic examples for `smoke`, independent of the OFF snapshot. |
| [`nova/data_download.py`](../nova/data_download.py) | Reads the source, keeps valid labels, and creates the dataset card and `labelled.parquet`. |
| [`nova/off_parquet.py`](../nova/off_parquet.py) | `extract_products()` converts the publisher’s nested Parquet format to the columns the project expects. |
| [`nova/data_clean.py`](../nova/data_clean.py) | `clean_products()` applies validations and writes an audit alongside `clean.parquet`. |
| [`nova/split.py`](../nova/split.py) | `make_split()` and `group_folds()` build partitions. `load_split()` reloads rows by the recorded barcode order. |
| [`nova/eda.py`](../nova/eda.py) | Training distributions, missingness, tag lift, and the small-tree feature screen. |
| [`nova/features.py`](../nova/features.py) | `FeatureBuilder` for tabular columns, `TextFeaturizer` for sparse text, and helpers for reading model arrays. |
| [`nova/models.py`](../nova/models.py) | `build_model()` creates classifiers, `suggest_params()` defines their searches, and `predict_proba()` aligns output classes. |
| [`nova/tune_train.py`](../nova/tune_train.py) | `cv_scores()`, `optimize()`, final fits, model bundles, and recovery of completed models. |
| [`nova/pca_experiment.py`](../nova/pca_experiment.py) | Standardized linear pipelines with and without PCA, variance summaries, and the component sweep. |
| [`nova/dt_analysis.py`](../nova/dt_analysis.py) | Decision-tree depth and pruning comparisons, diagrams, and readable rules. |
| [`nova/metrics.py`](../nova/metrics.py) | Score formulas, class and ordinal metrics, calibration bins, and bootstrap intervals. |
| [`nova/evaluate_test.py`](../nova/evaluate_test.py) | Scores the model bundles on one holdout, writes the ranking and per-class results, and compares the leaders with a paired bootstrap. |
| [`nova/analysis_groups.py`](../nova/analysis_groups.py) | Fits information subsets, computes recoverability ratios, and attributes the coalition gains. |
| [`nova/analysis_rule.py`](../nova/analysis_rule.py) | Implements the approximate marker rule and audits its agreements and disagreements. |
| [`nova/analysis_explain.py`](../nova/analysis_explain.py) | TreeSHAP, permutation importance, subgroup error plots, and confident mistakes. |
| [`nova/analysis_extra.py`](../nova/analysis_extra.py) | Label quality, isotonic calibration, maps, learning curves, alternate split, and country transfer. |
| [`src/topic1/cleaning.py`](../src/topic1/cleaning.py), [`exploration.py`](../src/topic1/exploration.py), and [root requirements](../requirements.txt) | Earlier assignment workflow. Its setup and sample figures are in [`data/README.md`](../data/README.md) and [`reports/figures/`](../reports/figures/). |

| Generated artifact | What you can verify |
| --- | --- |
| `nova/data/labelled.parquet` and `nova/data/clean.parquet` | The canonical rows before and after cleaning. |
| `nova/data/split_full.json` | The ordered lists of train and test barcodes. |
| `nova/data/matrices_full.npz` | Tabular arrays `X_train` and `X_test` of shapes `(120000, 649)` and `(30000, 649)`, class arrays `y_train` and `y_test`, and `groups_train`. |
| `nova/models/full/feature_builder.joblib` and the model `.joblib` bundles | Fitted schema and estimators. Bundles also record input type, settings, and fit time. The text bundle includes its vectorizer. Joblib executes code during deserialization, so use trusted files. |
| [`ALL_SUMMARIES.md`](../nova/results/full/ALL_SUMMARIES.md) | The findings from all stages and the complete metric table in one place. |
| [`tuning/`](../nova/results/full/tuning/) and [`best_params/`](../nova/results/full/best_params/) | The settings compared, their CV scores, and the selected configurations. |
| [`figures/`](../nova/results/full/figures/) and result CSVs | Measured evidence for reports and diagnostic claims. Pair each CSV with its stage summary to understand the protocol. |

## Read or run the pipeline

There are three modes because testing the mechanism and measuring the final score have very different costs. **`smoke`** checks that the stages work together using synthetic products. **`fast`** uses the real snapshot on a smaller sample for development. **`full`** runs the reported experiment and diagnostics on the full study sample. `fast` and `full` share the prepared real dataset. [Mode configuration](../nova/config.py) · [Setup guide](../README.md#run-the-pipeline)

| Mode | Product cap | Training rows used for tuning | CV folds |
| --- | ---: | ---: | ---: |
| `smoke` | 5,000 | 2,500 | 2 |
| `fast` | 30,000 | 12,000 | 3 |
| `full` | 150,000 | 40,000 | 3 |

From the project root in PowerShell, inspect outputs and help before running training. The commands below use the project’s existing Windows virtual environment.

```powershell
& .\.venv\Scripts\python.exe nova/run_all.py --help
Import-Csv nova/results/full/results_table.csv |
    Select-Object -First 5 model, macro_f1, accuracy
Get-Content -LiteralPath 'nova/results/full/console.log' -Tail 25

# Quick pipeline exercise with synthetic products
& .\.venv\Scripts\python.exe nova/run_all.py --mode smoke
```

`--only` selects stages whose inputs already exist. `--skip` omits stages. `--force` rebuilds specified stages. For example, `--only evaluate --force evaluate` recomputes evaluation from saved bundles. Without a forced rebuild, the runner checks completion stamps and reuses current outputs. It locks the workspace while writing shared pipeline artifacts. During the interrupted full run, five validated saved bundles were reused at restart. Training continued from the first unfinished model. Because trial files are committed at the end of a model’s search, an unfinished search may repeat on restart. The full run then completed with exit status zero. [Run log](../nova/results/full/run_log.csv) · [Console log](../nova/results/full/console.log)

### A read-only check you can try

The following example checks that the dataframe and the saved label array describe the same test rows in the same order. Subtracting one converts the human-facing 1–4 labels into the array’s 0–3 indices.

```powershell
@'
import sys
import numpy as np
sys.path.insert(0, "nova")
import config
from split import load_split

config.set_mode("full")
test = load_split("test")
with np.load(config.data_path("matrices_full.npz")) as arrays:
    assert np.array_equal(test["nova_group"].to_numpy(dtype=int) - 1,
                          arrays["y_test"])
print(test[["code", "brand_norm", "nova_group"]].head())
'@ | & .\.venv\Scripts\python.exe -
```

## Decide what the results support

**The strongest supported conclusion** is that a model can recover OFF’s recorded NOVA groups very well on this snapshot and brand-disjoint test. Ingredient tags account for much of that recovery. Nutrition also contains useful signal, with a visibly lower standalone score. To connect the numbers to the claim, always name the target, available inputs, and held-out population together.

| Boundary of the conclusion | What would extend it |
| --- | --- |
| OFF labels are derived from rules using some of the same fields as the predictors. | A blinded, independently labelled sample would measure agreement with a separate reference. |
| Only records with valid OFF labels participate, and reporting and country coverage vary. | Test on products with incomplete data, newer snapshots, and carefully defined country or product populations. |
| The grouping key is normalized brand, so related formulations across multiple brands can still share information. | Group by manufacturer or identify near-duplicate formulations and package sizes before splitting. |
| The training vocabulary contributes to CV validation features, and product bootstrap draws ignore brand clustering. | Fit vocabularies inside each validation fold and use a brand-level bootstrap to model within-brand dependence. |
| Trial budgets, final training sizes, and machine-level timings differ by model. | Use an explicit common resource budget and time the complete prediction path where that comparison matters. |

[Project report and complete methodology](NOVA_report.md) · [Report PDF](../output/pdf/NOVA_report.pdf)

## Try the ideas yourself

Work out each answer from the definition before checking it below.

| Question | Worked answer |
| --- | --- |
| What are `ingredients_text`, `ingredients_tags`, and `nova_group` doing in the same record? | The first is the package wording. The second is a normalized list of concepts. Both can become predictors. `nova_group` is the answer the model learns from and is evaluated against. |
| If a classifier flags three of four real NOVA 4 products and two other products, what happens when it stops flagging one of those two others? | Precision rises from `3/5` to `3/4`. Recall stays `3/4` because it still finds the same three true products. |
| Two bottles share a brand but have different barcodes. Can they land on different sides of the main split? | They remain together if the normalized brand values are the same. The barcode check also prevents the exact identifier from appearing on both sides. |
| Why fit the TF-IDF vectorizer before applying it to test text? | Fitting establishes the fragment columns and their weights from training evidence. Repeated transformation uses those fixed columns to produce vectors of the same meaning. |
| A feature group performs well on its own but dropping it hardly changes the full model. How can both happen? | Other groups may provide similar clues. Standalone performance asks what the group can do alone. Dropping it asks what cannot be recovered with the other groups still present. |
| Why can a small paired difference appear in the same direction in most bootstrap draws? | A difference can be small but consistent. The two models are scored on identical draws, which preserves the pairing of their successes and errors. |
| Is a 0.99 probability on one correct product evidence that the whole model is calibrated? | Calibration needs many predictions to compare confidence buckets with observed correctness. One row shows only that product’s estimate and outcome. |
| Where would you verify a claim about unseen brands and its impact on performance? | Start with `split.py` and `split_summary.csv` for the grouping protocol. Then read `split_ablation.csv` to compare with the separate random-split diagnostic. |

For more oral-exam practice, see the [60-question viva guide](NOVA_viva_guide.md). The [full results](../nova/results/full/ALL_SUMMARIES.md) connect the concepts to the recorded experiment.
