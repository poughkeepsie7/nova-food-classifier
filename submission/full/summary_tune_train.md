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
