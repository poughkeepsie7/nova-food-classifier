# NOVA full run

## data

- Source: https://huggingface.co/datasets/openfoodfacts/product-database/resolve/e49264ae39d1fb35f7abbc4915dbe715af06345b/food.parquet
- Licence: Open Database License (ODbL) for the database, Database Contents License (DbCL) for contents, and CC BY-SA for images.
- Download date (file mtime, UTC): 2026-11-27T21:38:52.307576+00:00
- Source rows: 4,807,583
- Labelled rows: 1,120,043
- NOVA 1: 133,115
- NOVA 2: 65,515
- NOVA 3: 204,477
- NOVA 4: 716,936
- Columns: code, product_name, brands, countries_tags, categories_tags, food_groups_tags, ingredients_text, ingredients_tags, additives_tags, additives_n, nova_group, nutriscore_grade, completeness, unique_scans_n, energy_kcal_100g, fat_100g, saturated_fat_100g, carbohydrates_100g, sugars_100g, fiber_100g, proteins_100g, salt_100g, sodium_100g

Products are crowd-sourced via the Open Food Facts app and website. OFF derives NOVA groups from ingredient, additive and category markers when product information supports a label.

## clean

Rows 1,120,043 to 1,120,022. Class counts {1: 133115, 2: 65515, 3: 204477, 4: 716936} to {1: 133114, 2: 65514, 3: 204472, 4: 716922}.
See cleaning_log.csv for rule-level counts.

## split

120,000 train and 30,000 test products with disjoint brands.
Largest class-share difference: 0.00 percentage points.

## eda

- Source labelled rows: 1,120,043, duplicate barcodes: 21.
- Training class shares: NOVA 1: 11.9%, NOVA 2: 5.8%, NOVA 3: 18.3%, NOVA 4: 64.0%
- Highest mean missingness: main_category, pnns_groups_1, pnns_groups_2, additives_tags, unique_scans_n
- Largest between-class missingness differences: additives_tags, ingredients_tags, ingredients_n, ingredients_text, additives_n
- NOVA 1 highest-lift tags: en:dry-durum-wheat-pasta (8.41×), en:squeezed-orange-juices (8.41×), en:walnut-kernels (8.41×)
- NOVA 2 highest-lift tags: en:lavender-honeys (17.10×), en:flower-honeys (17.10×), en:honeys-from-france (17.10×)
- NOVA 3 highest-lift tags: en:comte (5.48×), en:cow-camemberts (5.48×), fr:bloc-de-foie-gras-avec-morceaux (5.48×)
- NOVA 4 highest-lift tags: en:e132 (1.56×), en:grape-sugar (1.56×), en:e1422 (1.56×)
- No single feature reached macro-F1 0.85 in the leakage scan.

## tune_train

- majority | CV macro-F1 nan | 0.00 s on 120,000 rows | `{'balanced': False}`
- stratified_dummy | CV macro-F1 nan | 0.00 s on 120,000 rows | `{'balanced': False}`
- decision_tree | CV macro-F1 0.9646 | 12.36 s on 120,000 rows | `{'balanced': False, 'max_depth': 29, 'min_samples_leaf': 1, 'criterion': 'gini', 'ccp_alpha': 9.336200370420294e-05}`
- random_forest | CV macro-F1 0.9663 | 156.92 s on 120,000 rows | `{'balanced': False, 'n_estimators': 300, 'max_depth': 20, 'max_features': 0.2, 'min_samples_leaf': 1}`
- adaboost | CV macro-F1 0.9450 | 466.63 s on 120,000 rows | `{'balanced': False, 'n_estimators': 72, 'learning_rate': 0.7902619549708229, 'depth': 4}`
- gradient_boosting | CV macro-F1 0.9809 | 1905.18 s on 40,000 rows | `{'balanced': False, 'n_estimators': 391, 'learning_rate': 0.16317624457583127, 'max_depth': 5, 'subsample': 0.9579309401710595}`
- hist_gradient_boosting | CV macro-F1 0.9845 | 33.10 s on 120,000 rows | `{'balanced': True, 'max_iter': 348, 'learning_rate': 0.18548898342611833, 'max_leaf_nodes': 18, 'min_samples_leaf': 55, 'l2_regularization': 1.1856523603954902e-06}`
- xgboost | CV macro-F1 0.9846 | 66.03 s on 120,000 rows | `{'balanced': False, 'n_estimators': 657, 'learning_rate': 0.11111433992776701, 'subsample': 0.7667480468349898, 'colsample_bytree': 0.4025709993459844, 'reg_lambda': 0.11552909229176381, 'max_depth': 5, 'min_child_weight': 1}`
- lightgbm | CV macro-F1 0.9869 | 11.75 s on 120,000 rows | `{'balanced': True, 'n_estimators': 695, 'learning_rate': 0.05716596189131269, 'subsample': 0.9660183830073037, 'colsample_bytree': 0.7651199728273392, 'reg_lambda': 0.00635398916592506, 'num_leaves': 19, 'min_child_samples': 25}`
- catboost | CV macro-F1 0.9789 | 142.99 s on 120,000 rows | `{'balanced': False, 'iterations': 623, 'learning_rate': 0.29631262654010404, 'depth': 8, 'l2_leaf_reg': 2.738874621233546}`
- tfidf_logreg | CV macro-F1 0.8764 | 69.29 s on 120,000 rows | `{'C': 21.368329072358772, 'class_weight': None}`

## pca

- Components by variance threshold: 80% = 238, 90% = 324, 95% = 388, 99% = 501
- Best sweep dimension: 388.
- logreg: tuned CV macro-F1 0.9825, final fit 18.48 s.
- pca_logreg: tuned CV macro-F1 0.9765, final fit 20.15 s.

## dt

- Depth None peaks at CV macro-F1 0.9630.
- One-standard-error alpha: 3.108776e-05, with 529 leaves in the pruning split.
- Optuna decision tree parameters (defaults if untuned): `{'balanced': False, 'max_depth': 29, 'min_samples_leaf': 1, 'criterion': 'gini', 'ccp_alpha': 9.336200370420294e-05}`.

## evaluate

- lightgbm: macro-F1 0.9911 (95% CI 0.9896–0.9925), accuracy 0.9933, QWK 0.9918.
- Majority baseline macro-F1 0.1951.
- Paired bootstrap against xgboost: mean macro-F1 difference +0.0010, leading model wins 99.4% of resamples.

## groups

- Nutrition alone: macro-F1 0.6237, LRR 0.538.
- Additives alone: macro-F1 0.3631, LRR 0.211.
- Ingredients alone: macro-F1 0.9256, LRR 0.918.
- Category alone: macro-F1 0.6975, LRR 0.631.
- Metadata alone: macro-F1 0.3127, LRR 0.148.
- All groups: macro-F1 0.9911, against majority 0.1951.
- Shapley values sum to 0.7915 on the shared tuning subsample.

## rule

- Rule coverage 94.9%, accuracy 93.6%, macro-F1 0.6947 on covered products.
- lightgbm accuracy 99.3% overall.
- Among covered products, model alone correct 6.1%, rule alone correct 0.4%.
- Depth-five additives and ingredients tree macro-F1 0.8211.

## explain

- lightgbm test error rate 0.7%. Top directional confusion: NOVA 4 → NOVA 3 (113).
- SHAP model lightgbm, with Spearman correlation 0.787 between SHAP and permutation scores on the top 30 features.

## extra

- cleanlab flagged 121/40,000 tuning products (0.3%). Test macro-F1 0.9911 → 0.9911.
- Ingredient text is present for 95.3% of training products.
- lightgbm isotonic calibration on 24,000 held-out training products changed test ECE 0.0031 → 0.0142, macro-F1 0.9910 → 0.9904.
- UMAP embedding 15-NN CV accuracy: nutrition 0.6791, all 0.7831. Both maps were fitted on the plotted sample before scoring neighborhood overlap.
- Learning-curve test macro-F1 at 5% and 100% of train: decision_tree 0.9272 → 0.9672, lightgbm 0.9722 → 0.9911, random_forest 0.9467 → 0.9710.
- LightGBM macro-F1 was 0.9911 with a brand-grouped split and 0.9914 with a random split. The random split shared 6,647 brands across train and test.
- France-trained LightGBM macro-F1: France 0.9908, non-France 0.9794. Excluded 123 test products with missing country from both groups.

| model                  |   accuracy |   macro_f1 |   macro_f1_ci_low |   macro_f1_ci_high |   weighted_f1 |   precision_1 |   precision_2 |   precision_3 |   precision_4 |   recall_1 |   recall_2 |   recall_3 |   recall_4 |   f1_1 |   f1_2 |   f1_3 |   f1_4 |   roc_auc_ovr_macro |   roc_auc_1 |   roc_auc_2 |   roc_auc_3 |   roc_auc_4 |    qwk |   ordinal_mae |   severe_error_rate |    ece |   nova4_recall_at_p95 |   train_time_s |   infer_time_s |   infer_ms_per_1k |
|:-----------------------|-----------:|-----------:|------------------:|-------------------:|--------------:|--------------:|--------------:|--------------:|--------------:|-----------:|-----------:|-----------:|-----------:|-------:|-------:|-------:|-------:|--------------------:|------------:|------------:|------------:|------------:|-------:|--------------:|--------------------:|-------:|----------------------:|---------------:|---------------:|------------------:|
| lightgbm               |     0.9933 |     0.9911 |            0.9896 |             0.9925 |        0.9933 |        0.9875 |        0.9931 |        0.9757 |        0.9995 |     0.9961 |     0.9886 |     0.9958 |     0.9924 | 0.9918 | 0.9909 | 0.9856 | 0.9960 |              0.9996 |      0.9999 |      0.9998 |      0.9994 |      0.9995 | 0.9918 |        0.0096 |              0.0018 | 0.0030 |                0.9984 |        11.7465 |         0.9199 |           30.6641 |
| xgboost                |     0.9926 |     0.9901 |            0.9884 |             0.9915 |        0.9927 |        0.9883 |        0.9931 |        0.9754 |        0.9984 |     0.9933 |     0.9858 |     0.9934 |     0.9929 | 0.9908 | 0.9894 | 0.9843 | 0.9957 |              0.9996 |      0.9998 |      0.9998 |      0.9993 |      0.9994 | 0.9908 |        0.0106 |              0.0022 | 0.0034 |                0.9980 |        66.0264 |         0.3671 |           12.2371 |
| catboost               |     0.9908 |     0.9875 |            0.9857 |             0.9891 |        0.9908 |        0.9839 |        0.9903 |        0.9761 |        0.9964 |     0.9910 |     0.9846 |     0.9845 |     0.9931 | 0.9874 | 0.9874 | 0.9803 | 0.9948 |              0.9995 |      0.9998 |      0.9997 |      0.9990 |      0.9994 | 0.9885 |        0.0133 |              0.0027 | 0.0056 |                0.9981 |       142.9885 |         0.0514 |            1.7141 |
| logreg                 |     0.9916 |     0.9874 |            0.9857 |             0.9891 |        0.9917 |        0.9804 |        0.9813 |        0.9778 |        0.9987 |     0.9936 |     0.9852 |     0.9900 |     0.9923 | 0.9869 | 0.9832 | 0.9838 | 0.9955 |              0.9993 |      0.9997 |      0.9993 |      0.9990 |      0.9992 | 0.9880 |        0.0130 |              0.0031 | 0.0039 |                0.9977 |        18.4752 |         0.1918 |            6.3946 |
| hist_gradient_boosting |     0.9893 |     0.9843 |            0.9822 |             0.9862 |        0.9894 |        0.9798 |        0.9789 |        0.9653 |        0.9992 |     0.9941 |     0.9766 |     0.9920 |     0.9889 | 0.9869 | 0.9778 | 0.9785 | 0.9940 |              0.9947 |      0.9983 |      0.9883 |      0.9956 |      0.9967 | 0.9875 |        0.0150 |              0.0030 | 0.0046 |                0.9949 |        33.0983 |         0.6589 |           21.9630 |
| pca_logreg             |     0.9893 |     0.9834 |            0.9813 |             0.9854 |        0.9893 |        0.9795 |        0.9750 |        0.9738 |        0.9970 |     0.9891 |     0.9778 |     0.9836 |     0.9920 | 0.9842 | 0.9764 | 0.9786 | 0.9945 |              0.9990 |      0.9994 |      0.9990 |      0.9987 |      0.9988 | 0.9857 |        0.0161 |              0.0037 | 0.0008 |                0.9973 |        20.1450 |         0.2069 |            6.8978 |
| gradient_boosting      |     0.9875 |     0.9828 |            0.9807 |             0.9847 |        0.9875 |        0.9829 |        0.9818 |        0.9716 |        0.9934 |     0.9835 |     0.9823 |     0.9744 |     0.9924 | 0.9832 | 0.9821 | 0.9730 | 0.9929 |              0.9990 |      0.9997 |      0.9992 |      0.9983 |      0.9989 | 0.9842 |        0.0184 |              0.0043 | 0.0029 |                0.9973 |      1905.1773 |         2.3950 |           79.8326 |
| random_forest          |     0.9760 |     0.9710 |            0.9688 |             0.9732 |        0.9759 |        0.9614 |        0.9907 |        0.9676 |        0.9797 |     0.9790 |     0.9749 |     0.9266 |     0.9896 | 0.9701 | 0.9828 | 0.9466 | 0.9846 |              0.9985 |      0.9994 |      0.9993 |      0.9972 |      0.9981 | 0.9691 |        0.0352 |              0.0072 | 0.0243 |                0.9952 |       156.9174 |         0.3766 |           12.5535 |
| decision_tree          |     0.9734 |     0.9672 |            0.9647 |             0.9697 |        0.9733 |        0.9786 |        0.9781 |        0.9428 |        0.9806 |     0.9728 |     0.9681 |     0.9306 |     0.9862 | 0.9757 | 0.9731 | 0.9367 | 0.9834 |              0.9951 |      0.9982 |      0.9950 |      0.9921 |      0.9950 | 0.9742 |        0.0345 |              0.0058 | 0.0033 |                0.9936 |        12.3628 |         0.0916 |            3.0522 |
| adaboost               |     0.9506 |     0.9453 |            0.9423 |             0.9480 |        0.9510 |        0.9220 |        0.9789 |        0.8744 |        0.9767 |     0.9680 |     0.9801 |     0.9076 |     0.9570 | 0.9445 | 0.9795 | 0.8907 | 0.9668 |              0.9862 |      0.9960 |      0.9989 |      0.9650 |      0.9848 | 0.9403 |        0.0705 |              0.0138 | 0.6717 |                0.9524 |       466.6306 |         0.7003 |           23.3434 |
| tfidf_logreg           |     0.9426 |     0.9061 |            0.9016 |             0.9111 |        0.9426 |        0.9106 |        0.8352 |        0.8876 |        0.9747 |     0.8654 |     0.9242 |     0.8808 |     0.9763 | 0.8874 | 0.8775 | 0.8841 | 0.9755 |              0.9894 |      0.9898 |      0.9908 |      0.9832 |      0.9939 | 0.9344 |        0.0806 |              0.0181 | 0.0067 |                0.9916 |        69.2860 |         0.0303 |            1.0111 |
| stratified_dummy       |     0.4632 |     0.2529 |            0.2477 |             0.2581 |        0.4616 |        0.1240 |        0.0677 |        0.1823 |        0.6377 |     0.1217 |     0.0672 |     0.1786 |     0.6439 | 0.1228 | 0.0674 | 0.1804 | 0.6408 |              0.5010 |      0.5028 |      0.5048 |      0.4999 |      0.4966 | 0.0002 |        0.9568 |              0.2679 | 0.5368 |                0.0000 |         0.0029 |         0.0017 |            0.0564 |
| majority               |     0.6401 |     0.1951 |            0.1941 |             0.1962 |        0.4996 |        0.0000 |        0.0000 |        0.0000 |        0.6401 |     0.0000 |     0.0000 |     0.0000 |     1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7806 |              0.5000 |      0.5000 |      0.5000 |      0.5000 |      0.5000 | 0.0000 |        0.6561 |              0.1774 | 0.3599 |                0.0000 |         0.0040 |         0.0003 |            0.0095 |
