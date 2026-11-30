# Predicting NOVA groups

Full experiment on the Open Food Facts product database · November 2026

[GitHub repository](https://github.com/poughkeepsie7/nova-food-classifier)

## 1 Introduction & dataset

This study predicts the NOVA groups recorded by Open Food Facts (OFF). NOVA 1 covers unprocessed or minimally processed foods, NOVA 2 processed culinary ingredients, NOVA 3 processed foods, and NOVA 4 ultra-processed foods. Contributors record package information through the OFF app and website. OFF derives labels using ingredient, additive, and category markers. The experiment measures agreement with those recorded labels.

The publisher Parquet snapshot contains 4,807,583 products, of which 1,120,043 have valid NOVA labels. Its archive timestamp was November 27, 2026 at 21:38 UTC. The requested CSV endpoint returned HTTP 403, so both real-data runs used the same checksum-verified publisher Parquet revision. The database is under ODbL, its contents under DbCL, and images under CC BY-SA. [Pinned export](https://huggingface.co/datasets/openfoodfacts/product-database/resolve/e49264ae39d1fb35f7abbc4915dbe715af06345b/food.parquet) · [Local dataset card](../submission/DATASET_CARD.md)

## 2 Exploratory analysis

NOVA 4 accounted for 64.0% of training products and NOVA 2 for 5.8%. Ingredient and additive fields had some of the largest class differences in missingness. The single-feature leakage scan found no feature with macro-F1 of 0.85 or higher. The joint signal from marker-related features remains strong, as the ablations show. [Class distribution](../submission/full/figures/eda/class_distribution.png) · [Missingness by class](../submission/full/figures/eda/missingness_by_class.png) · [EDA summary](../submission/full/summary_eda.md)

## 3 Cleaning & preprocessing decisions with reasons

Cleaning retained 1,120,022 products after resolving 21 duplicate barcodes. Keeping the most complete record preserves fields needed for joins and feature generation. Nutrient range and mass-balance checks cleared implausible measurements. The pipeline filled missing salt from plausible sodium values and flagged large energy inconsistencies. It removed explicit NOVA and ultra-processed tags before building features. The Parquet source lacked `main_category` and both PNNS fields, so the pipeline used available category tags and treated those missing fields as unavailable. [Cleaning audit](../submission/full/cleaning_log.csv)

<!-- page -->

## 4 Train/test split design

The stratified full sample contained 150,000 products. The pipeline assigned 120,000 to training and 30,000 to test, with no shared normalized brands or barcodes. Unbranded products received barcode-specific groups. Grouped cross-validation and tuning took place within the training partition. [Split counts](../submission/full/split_summary.csv)

| NOVA group | Training products | Test products | Test share |
| --- | ---: | ---: | ---: |
| 1 | 14,261 | 3,566 | 11.89% |
| 2 | 7,019 | 1,755 | 5.85% |
| 3 | 21,908 | 5,476 | 18.25% |
| 4 | 76,812 | 19,203 | 64.01% |

## 5 Feature engineering

The tabular encoding has 649 columns across nutrition, additives, ingredients, category, and metadata. Nutrition combines measurements, safe ratios, and missingness indicators. The text classifier uses sparse character n-gram TF-IDF from ingredient lists. OFF supplies parsed ingredient and additive tags and category and food-group taxonomies. The metadata group includes country tags, brand frequency, record completeness, scan counts, and a product-name presence flag. The pipeline excludes the derived Nutri-Score and explicit NOVA tags. [Feature list](../submission/full/feature_list.csv)

## 6 Model setup & tuning

The comparison includes two dummy baselines, a decision tree, random forest, six boosting variants, and logistic regression on tabular, PCA, and ingredient-text inputs. Optuna selected candidates by grouped CV macro-F1 on 40,000 training products. Tag vocabularies, brand frequencies, and TF-IDF were fitted once on the full training partition before CV. The optimization therefore reused those encodings across folds. Classical gradient boosting used a stratified 40,000-product final fit. LightGBM’s 695-tree, 19-leaf configuration scored 0.9869 in this validation setup. [Tuned parameters and fits](../submission/full/summary_tune_train.md)

The PCA sweep selected 388 components, corresponding to 95% cumulative variance. The PCA and plain logistic pipelines refit their imputation and scaling per CV fold, and the PCA pipeline also refit its projection. Their tuning scores were 0.9765 and 0.9825, respectively. The tree benchmark used depth 29 and pruning alpha 0.00009336, selected jointly with the other settings by Optuna. A separate pruning sweep chose alpha 0.00003109 under the one-standard-error rule. [PCA comparison](../submission/full/figures/pca/f1_vs_components.png) · [Tree analysis](../submission/full/summary_dt.md)

<!-- page -->

## 7 Results

LightGBM led at 0.9911 macro-F1, with a 95% bootstrap interval from 0.9896 to 0.9925 and 99.33% accuracy. The majority baseline scored 0.1951 macro-F1. In paired resampling, LightGBM’s mean macro-F1 advantage over XGBoost was 0.0010. It scored higher in 99.4% of resamples. Latency is measured on the local machine. [All model metrics](../submission/full/results_table.csv) · [F1 vs. latency](../submission/full/figures/results/pareto.png)

### Overall accuracy and discrimination

| Model                  |   Accuracy |   Macro-F1 |   95% CI low |   95% CI high |   Weighted F1 |   Macro AUC |
|:-----------------------|-----------:|-----------:|-------------:|--------------:|--------------:|------------:|
| lightgbm               |     0.9933 |     0.9911 |       0.9896 |        0.9925 |        0.9933 |      0.9996 |
| xgboost                |     0.9926 |     0.9901 |       0.9884 |        0.9915 |        0.9927 |      0.9996 |
| catboost               |     0.9908 |     0.9875 |       0.9857 |        0.9891 |        0.9908 |      0.9995 |
| logreg                 |     0.9916 |     0.9874 |       0.9857 |        0.9891 |        0.9917 |      0.9993 |
| hist_gradient_boosting |     0.9893 |     0.9843 |       0.9822 |        0.9862 |        0.9894 |      0.9947 |
| pca_logreg             |     0.9893 |     0.9834 |       0.9813 |        0.9854 |        0.9893 |      0.9990 |
| gradient_boosting      |     0.9875 |     0.9828 |       0.9807 |        0.9847 |        0.9875 |      0.9990 |
| random_forest          |     0.9760 |     0.9710 |       0.9688 |        0.9732 |        0.9759 |      0.9985 |
| decision_tree          |     0.9734 |     0.9672 |       0.9647 |        0.9697 |        0.9733 |      0.9951 |
| adaboost               |     0.9506 |     0.9453 |       0.9423 |        0.9480 |        0.9510 |      0.9862 |
| tfidf_logreg           |     0.9426 |     0.9061 |       0.9016 |        0.9111 |        0.9426 |      0.9894 |
| stratified_dummy       |     0.4632 |     0.2529 |       0.2477 |        0.2581 |        0.4616 |      0.5010 |
| majority               |     0.6401 |     0.1951 |       0.1941 |        0.1962 |        0.4996 |      0.5000 |

### Per-class precision, recall, and F1

| Model                  | NOVA 1 P / R / F1        | NOVA 2 P / R / F1        | NOVA 3 P / R / F1        | NOVA 4 P / R / F1        |
|:-----------------------|:-------------------------|:-------------------------|:-------------------------|:-------------------------|
| lightgbm               | 0.9875 / 0.9961 / 0.9918 | 0.9931 / 0.9886 / 0.9909 | 0.9757 / 0.9958 / 0.9856 | 0.9995 / 0.9924 / 0.9960 |
| xgboost                | 0.9883 / 0.9933 / 0.9908 | 0.9931 / 0.9858 / 0.9894 | 0.9754 / 0.9934 / 0.9843 | 0.9984 / 0.9929 / 0.9957 |
| catboost               | 0.9839 / 0.9910 / 0.9874 | 0.9903 / 0.9846 / 0.9874 | 0.9761 / 0.9845 / 0.9803 | 0.9964 / 0.9931 / 0.9948 |
| logreg                 | 0.9804 / 0.9936 / 0.9869 | 0.9813 / 0.9852 / 0.9832 | 0.9778 / 0.9900 / 0.9838 | 0.9987 / 0.9923 / 0.9955 |
| hist_gradient_boosting | 0.9798 / 0.9941 / 0.9869 | 0.9789 / 0.9766 / 0.9778 | 0.9653 / 0.9920 / 0.9785 | 0.9992 / 0.9889 / 0.9940 |
| pca_logreg             | 0.9795 / 0.9891 / 0.9842 | 0.9750 / 0.9778 / 0.9764 | 0.9738 / 0.9836 / 0.9786 | 0.9970 / 0.9920 / 0.9945 |
| gradient_boosting      | 0.9829 / 0.9835 / 0.9832 | 0.9818 / 0.9823 / 0.9821 | 0.9716 / 0.9744 / 0.9730 | 0.9934 / 0.9924 / 0.9929 |
| random_forest          | 0.9614 / 0.9790 / 0.9701 | 0.9907 / 0.9749 / 0.9828 | 0.9676 / 0.9266 / 0.9466 | 0.9797 / 0.9896 / 0.9846 |
| decision_tree          | 0.9786 / 0.9728 / 0.9757 | 0.9781 / 0.9681 / 0.9731 | 0.9428 / 0.9306 / 0.9367 | 0.9806 / 0.9862 / 0.9834 |
| adaboost               | 0.9220 / 0.9680 / 0.9445 | 0.9789 / 0.9801 / 0.9795 | 0.8744 / 0.9076 / 0.8907 | 0.9767 / 0.9570 / 0.9668 |
| tfidf_logreg           | 0.9106 / 0.8654 / 0.8874 | 0.8352 / 0.9242 / 0.8775 | 0.8876 / 0.8808 / 0.8841 | 0.9747 / 0.9763 / 0.9755 |
| stratified_dummy       | 0.1240 / 0.1217 / 0.1228 | 0.0677 / 0.0672 / 0.0674 | 0.1823 / 0.1786 / 0.1804 | 0.6377 / 0.6439 / 0.6408 |
| majority               | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.6401 / 1.0000 / 0.7806 |

<!-- page -->

### Results continued

### Ordinal agreement and calibration

| Model                  |    QWK |   Ordinal MAE |   Severe error |    ECE |   NOVA 4 recall at P ≥ .95 |
|:-----------------------|-------:|--------------:|---------------:|-------:|---------------------------:|
| lightgbm               | 0.9918 |        0.0096 |         0.0018 | 0.0030 |                     0.9984 |
| xgboost                | 0.9908 |        0.0106 |         0.0022 | 0.0034 |                     0.9980 |
| catboost               | 0.9885 |        0.0133 |         0.0027 | 0.0056 |                     0.9981 |
| logreg                 | 0.9880 |        0.0130 |         0.0031 | 0.0039 |                     0.9977 |
| hist_gradient_boosting | 0.9875 |        0.0150 |         0.0030 | 0.0046 |                     0.9949 |
| pca_logreg             | 0.9857 |        0.0161 |         0.0037 | 0.0008 |                     0.9973 |
| gradient_boosting      | 0.9842 |        0.0184 |         0.0043 | 0.0029 |                     0.9973 |
| random_forest          | 0.9691 |        0.0352 |         0.0072 | 0.0243 |                     0.9952 |
| decision_tree          | 0.9742 |        0.0345 |         0.0058 | 0.0033 |                     0.9936 |
| adaboost               | 0.9403 |        0.0705 |         0.0138 | 0.6717 |                     0.9524 |
| tfidf_logreg           | 0.9344 |        0.0806 |         0.0181 | 0.0067 |                     0.9916 |
| stratified_dummy       | 0.0002 |        0.9568 |         0.2679 | 0.5368 |                     0.0000 |
| majority               | 0.0000 |        0.6561 |         0.1774 | 0.3599 |                     0.0000 |

### Per-class AUC and elapsed time

| Model                  |   AUC 1 |   AUC 2 |   AUC 3 |   AUC 4 |   Train (s) |   Infer (s) |   Infer ms / 1k |
|:-----------------------|--------:|--------:|--------:|--------:|------------:|------------:|----------------:|
| lightgbm               |  0.9999 |  0.9998 |  0.9994 |  0.9995 |     11.7465 |      0.9199 |         30.6641 |
| xgboost                |  0.9998 |  0.9998 |  0.9993 |  0.9994 |     66.0264 |      0.3671 |         12.2371 |
| catboost               |  0.9998 |  0.9997 |  0.9990 |  0.9994 |    142.9885 |      0.0514 |          1.7141 |
| logreg                 |  0.9997 |  0.9993 |  0.9990 |  0.9992 |     18.4752 |      0.1918 |          6.3946 |
| hist_gradient_boosting |  0.9983 |  0.9883 |  0.9956 |  0.9967 |     33.0983 |      0.6589 |         21.9630 |
| pca_logreg             |  0.9994 |  0.9990 |  0.9987 |  0.9988 |     20.1450 |      0.2069 |          6.8978 |
| gradient_boosting      |  0.9997 |  0.9992 |  0.9983 |  0.9989 |   1905.1773 |      2.3950 |         79.8326 |
| random_forest          |  0.9994 |  0.9993 |  0.9972 |  0.9981 |    156.9174 |      0.3766 |         12.5535 |
| decision_tree          |  0.9982 |  0.9950 |  0.9921 |  0.9950 |     12.3628 |      0.0916 |          3.0522 |
| adaboost               |  0.9960 |  0.9989 |  0.9650 |  0.9848 |    466.6306 |      0.7003 |         23.3434 |
| tfidf_logreg           |  0.9898 |  0.9908 |  0.9832 |  0.9939 |     69.2860 |      0.0303 |          1.0111 |
| stratified_dummy       |  0.5028 |  0.5048 |  0.4999 |  0.4966 |      0.0029 |      0.0017 |          0.0564 |
| majority               |  0.5000 |  0.5000 |  0.5000 |  0.5000 |      0.0040 |      0.0003 |          0.0095 |

<!-- page -->

## 8 Extra analysis

The selected activities are B, C, and E. Each comparison covers the same 13 fitted models on the same 30,000 held-out products. Replaying the saved bundles reproduced all 13 original confusion matrices. [Submission artifacts](../submission/README.md)

### B. Data and Prediction Visualization

The training distribution and missingness plots describe the inputs. The test recall chart compares how often each model recovers each recorded group. The majority baseline assigns every product to NOVA 4. LightGBM recovered 98.86% of NOVA 2, the least common group. NOVA 3 recall was 99.58% for LightGBM, 92.66% for random forest, and 88.08% for the ingredient-only text classifier. [Training class distribution](../submission/full/figures/eda/class_distribution.png) · [Confusion matrices](../submission/full/figures/confusion/) · [One-vs-rest ROC curves](../submission/full/figures/roc/)

![Figure 1. Recall by model and recorded NOVA group](../submission/full/figures/comparison/recall_by_class.png)

### C. Model Efficiency

LightGBM led in macro-F1 and took 30.66 ms per 1,000 prepared rows. CatBoost gave up 0.0036 macro-F1 and took 1.71 ms on the same batch scale. Saved assets occupied 6.61 MiB for LightGBM, 6.72 MiB for CatBoost, and 71.65 MiB for random forest. Asset sizes include the shared tabular feature builder where applicable. Fit timings cover the final estimator fit. Prediction timings exclude feature preparation and model loading. The classical booster took about 1,905 seconds even with a smaller fit sample. [All efficiency measurements](../submission/full/model_efficiency.csv) · [F1 versus latency](../submission/full/figures/results/pareto.png) · [Asset sizes](../submission/full/figures/comparison/model_sizes.png)

<!-- page -->

### E. Error Analysis

The most frequent directional error was between NOVA 3 and 4 for all 13 models. LightGBM predicted NOVA 3 for 113 NOVA 4 products, while random forest predicted NOVA 4 for 334 NOVA 3 products. The models also differed when ingredient text was unavailable. The text classifier's error rate rose from 5.43% on products with text to 11.76% on products without it. In the 1,437-product missing-text slice, 1,268 products were NOVA 2 and none were NOVA 3 or 4. Several tabular models classified this slice perfectly. This class mix and the remaining tabular inputs help explain why a low error rate there does not establish general resilience to missing text. [Error pairs for all models](../submission/full/error_summary.csv) · [Matched slices and class support](../submission/full/error_slices.csv)

![Figure 2. Errors with and without ingredient text](../submission/full/figures/comparison/errors_by_ingredient_text.png)

### Supplementary information-group and marker analyses

Ingredient-only LightGBM reached 0.9256 macro-F1, recovering 91.8% of the all-groups gain over the majority baseline. Nutrition alone reached 0.6237, category 0.6975, additives 0.3631, and metadata 0.3127. Removing the entire metadata group left LightGBM at **0.9903 macro-F1**, compared with **0.9911** using all groups. The reduced configuration combines nutrition, ingredients, additives, and categories and still uses OFF-derived tags. It excludes OFF completeness and scan counts along with the other metadata. The approximate marker rule scored 0.6947 macro-F1 on the 94.9% of products it covered. [Ablation table](../submission/full/group_ablation.csv) · [Group Shapley values](../submission/full/group_shapley.csv) · [Rule confusion matrix](../submission/full/figures/rule/rule_confusion.png)

<!-- page -->

### Label quality, ordinal agreement, and calibration

Cleanlab flagged 121 of 40,000 tuning products for review. Removing those products left LightGBM test macro-F1 at 0.9911 to four decimals. The leading test model achieved 0.9918 quadratic weighted kappa and an ordinal mean absolute error of 0.0096 NOVA groups. In the separate calibration experiment, isotonic calibration increased test expected calibration error from 0.0031 to 0.0142 and reduced macro-F1 from 0.9910 to 0.9904. [Label audit](../submission/full/label_issues_summary.csv) · [Reliability plot](../submission/full/figures/extra/reliability.png)

### 2D structure, learning curves, and transfer

On the fitted UMAP views, 15-nearest-neighbor CV accuracy was 0.6791 for nutrition and 0.7831 with all features. LightGBM macro-F1 increased from 0.9722 with 5% of the training data to 0.9911 with all training products. A random split reached 0.9914 and shared 6,647 brands across partitions. That small difference leaves the size of any brand leakage effect uncertain. France-trained LightGBM scored 0.9908 on French products and 0.9794 on non-French products. The country comparison omitted 123 test products with unknown primary country. [Full-feature UMAP](../submission/full/figures/extra/umap_all.png) · [Learning curves](../submission/full/figures/extra/learning_curves.png) · [Split study](../submission/full/split_ablation.csv) · [Country study](../submission/full/cross_country.csv)

## 9 Limitations

- The OFF labels are rule-derived. Ingredient and additive features can partly reconstruct the labeling process. The marker-rule implementation is approximate and its coverage depends on ingredient tags.
- European and French representation, incomplete ingredient lists, and the use of a single snapshot limit generalization.
- The full run samples 150,000 labelled products. Classical gradient boosting uses a smaller final training sample, which affects fit-time comparisons.
- Cross-validation rows contributed to tag vocabularies, brand frequencies, and TF-IDF statistics. Tuning scores can therefore be optimistic, and the size of the effect is unknown. The held-out products took no part in feature fitting or model selection.
- The reported intervals resample products from one holdout. They can understate dependence among products within the same held-out brand.

## 10 Conclusion

LightGBM recovered the OFF NOVA label with 0.9911 macro-F1 on a brand-disjoint test set. Ingredient features accounted for the strongest individual signal, and nutrition alone reached 0.6237. Together, those findings quantify how much of the recorded label can be recovered from each kind of product information on this snapshot.

The local dashboard opens the published benchmark and lets users inspect all 13 models. With the saved full-run ingredient bundle installed, it also takes an ingredient list and returns four fitted model scores. [Dashboard instructions](../README.md#interactive-dashboard)

Project resources: [Setup and run order](../README.md#run-the-pipeline) · [Pipeline dependencies](../nova/requirements.txt) · [Pipeline entry point](../nova/run_all.py) · [Dashboard implementation](../nova/app.py) · [PCA explained variance](../submission/full/figures/pca/cumulative_variance.png) · [PCA summary](../submission/full/summary_pca.md)
