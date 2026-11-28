# NOVA group prediction viva guide

## Data and labels

**1. What does this project predict?** It predicts the NOVA group recorded for a food product in Open Food Facts (OFF), using information available about that product.

**2. What do the four NOVA groups represent?** NOVA 1 covers unprocessed or minimally processed foods. NOVA 2 covers processed culinary ingredients. NOVA 3 covers processed foods. NOVA 4 covers ultra-processed foods.

**3. Where do the products and labels come from?** Contributors add package information through the OFF app and website. OFF derives the NOVA label using ingredient, additive and category markers. The pipeline retains valid labels from 1 through 4.

**4. Which dataset snapshot did you use?** The dataset card records the exact publisher URL, download timestamp and counts before cleaning. Both real-data modes share that same snapshot. [Dataset card](../nova/data/DATASET_CARD.md)

**5. What do the data licences cover?** ODbL applies to the database, DbCL to its contents and CC BY-SA to product images. The pipeline uses product records and derives tabular and text features from them. [Open Food Facts licence guidance](https://openfoodfacts.github.io/documentation/docs/Product-Opener/api/tutorials/license-be-on-the-legal-side/)

## Leakage and label proxies

**6. Your accuracy is very high — is that leakage?** The answer depends on the intended use. OFF computes NOVA from ingredient and additive markers, so a classifier using those markers can partly relearn the labeling rule. The nutrition-only results and group ablation quantify how performance changes with access to those markers.

**7. What explicit label fields are excluded?** The loader retains `nova_group` as the target. The cleaner removes NOVA and ultra-processed tags. The builder excludes target-like names from the vocabularies.

**8. Why exclude Nutri-Score?** Nutri-Score is a derived score. Excluding it keeps the nutrition block centered on recorded measurements and their ratios when assessing what nutrition alone can recover.

**9. What does the single-feature leakage scan tell you?** A small tree estimates how well each candidate feature predicts training labels. A high result suggests inspecting the feature's origin and relationship to label generation.

**10. Why can train-fitted vocabularies still affect CV scores?** Vocabularies see every training row before model CV. A held-out CV fold therefore helps choose which features exist. The final test rows contribute no vocabulary information.

## Cleaning

**11. Why read barcodes as strings?** Leading zeroes matter for joining the original product, its split assignment and its evaluation records.

**12. How are duplicate barcodes handled?** The cleaner keeps the most complete row after trimming strings. Source order breaks ties.

**13. Why check nutrient ranges?** Negative nutrient values, mass above 100 g per 100 g and energy above 900 kcal per 100 g are implausible. Missing values preserve the distinction between a cleared measurement and a recorded zero.

**14. Why compare sugars with carbohydrates and saturated fat with fat?** Each quantity is a component of its parent measurement. A component greater than its parent fails the consistency check.

**15. How does the pipeline use sodium and energy?** It fills plausible missing salt from sodium multiplied by 2.5. It flags substantial differences between recorded energy and an estimate from the macronutrients.

## Train/test split

**16. Why group products by normalized brand?** Related formulations can appear in several packages or flavors. Holding whole brands together makes it harder for a model to benefit from those similarities across the split.

**17. How are unbranded products grouped?** Each receives a barcode-specific group. A common group would move every unbranded product together and could dominate one fold.

**18. Where is the split stored?** The mode-specific split JSON stores ordered train and test barcode lists. Every table and matrix loader recovers the same row order by barcode.

**19. How does hyperparameter tuning use the split?** Trials use stratified grouped folds within a sampled portion of the training partition. Holdout evaluation runs once the fitted bundles exist.

**20. What does the random-split ablation control for?** It uses the same pool of sampled products and a fresh feature builder. Changing the split design exposes how a conventional random estimate differs when brands can occur on both sides.

## Features

**21. What are the five information groups?** Nutrition, additives, ingredients, category and metadata. Their columns remain identifiable so an experiment can select any combination.

**22. What distinguishes one-hot from multi-hot encoding?** A PNNS field chooses one category or a fallback bucket. A list of ingredients or additives can turn on several tag columns in the same row.

**23. How are tag vocabularies built?** Tags are counted across training products, filtered by minimum frequency and capped per field. Unseen test tags leave the existing columns unchanged.

**24. Why retain both nutrient values and missingness indicators?** Missing values support model-specific handling. Indicators let a model learn whether disclosure patterns themselves are associated with the observed labels.

**25. Why use ratios such as sugars divided by carbohydrates?** A ratio expresses composition within a parent quantity. The implementation leaves ratios missing when the denominator is missing or nonpositive.

**26. How does the text model represent ingredients?** It uses sparse TF-IDF over character n-grams. This can capture pieces of ingredient names, spelling variants and related forms across languages.

## Baselines and trees

**27. What does the majority baseline establish?** It predicts the most common training class for every product. Its accuracy can be substantial on imbalanced data even though it recovers only one class.

**28. What does the stratified dummy do?** It draws labels from the observed training-class proportions using a fixed seed. It provides a second model-free comparison.

**29. How is decision-tree complexity controlled?** Depth, minimum leaf size and cost-complexity pruning limit the tree. The depth curve shows the trade-off between training fit and grouped validation performance.

**30. How does a random forest improve a single tree?** It averages probabilities from trees fit on bootstrap samples and randomized feature subsets. This typically reduces variance and increases prediction work per row.

## Boosting variants

**31. How does AdaBoost learn?** It iteratively upweights examples missed by previous weak learners and combines the learners. This implementation tunes the depth of the underlying trees.

**32. How does classical sklearn gradient boosting learn?** It fits trees stage by stage to gradients of a multiclass loss. The dense split search and the trees fitted per class increase the computational cost.

**33. How does histogram gradient boosting speed up training?** It bins feature values before tree building and searches candidate splits over the bins. It can learn where to send missing values.

**34. What distinguishes XGBoost?** It uses gradient and curvature information, regularized split gains and histogram-based split finding. Learning rate, depth and sampling control its fit.

**35. What distinguishes LightGBM?** It uses histogram splits and grows the leaf with strongest gain. The number of leaves, minimum child size and sampling constrain this growth.

**36. What distinguishes CatBoost?** It can use ordered statistics for native categorical inputs and commonly uses symmetric trees. This experiment supplies the same numeric matrix to all tabular models, so its native categorical encoder is unused.

**37. Which models need explicit imputation here?** The decision tree, random forest, AdaBoost and classical gradient boosting use a median-imputation pipeline. Histogram gradient boosting and the external boosters receive the numeric matrix with missing entries.

**38. Does a faster training time imply faster inference?** Inference depends on the final number and structure of trees, preprocessing and hardware. The report measures fit time and prediction time separately.

## Linear models and PCA

**39. What does logistic regression learn?** It learns linear scores in its input space and turns them into four class probabilities. Regularization controls the strength of its coefficients.

**40. Why compare logistic regression with and without PCA?** Keeping the classifier family fixed isolates the effect of projecting standardized numeric features onto principal components.

**41. What does an explained-variance threshold mean?** It gives the number of components whose cumulative variance reaches that threshold. The best prediction dimension is selected by grouped CV macro-F1.

**42. Why standardize before PCA?** Otherwise a large numerical scale can dominate variance. Standardization makes components reflect patterns across feature types.

**43. Why can the text model work with sparse arrays?** Each document contains a small fraction of the fitted character n-grams. Sparse storage and the SAGA solver exploit that structure.

## Metrics

**44. Why use macro-F1 as the primary metric?** It gives each of the four classes equal weight, including the minority classes. Accuracy and weighted F1 provide complementary views.

**45. What does one-versus-rest ROC-AUC measure?** It measures how well a class score ranks members above nonmembers. The macro AUC averages across classes with a defined AUC.

**46. What does quadratic weighted kappa measure?** QWK measures agreement beyond chance and assigns larger penalties to errors between classes that are farther apart.

**47. What are ordinal MAE and the severe error rate?** Ordinal MAE averages the absolute class-distance error. The severe error rate is the share of predictions at least two NOVA groups away.

**48. What does expected calibration error measure?** ECE bins the leading predicted confidence and compares each bin's mean confidence with its observed accuracy. It weights the gaps by bin size.

**49. What does NOVA 4 recall at 95% precision measure?** It is the greatest recall for NOVA 4 among score thresholds achieving at least 95% precision on the held-out data.

**50. What is the label recoverability ratio?** LRR divides a subset's macro-F1 gain over the majority baseline by the all-groups model's gain over that baseline.

## Results

**51. Which model led the full run?** LightGBM led with macro-F1 0.9911 (95% CI 0.9896 to 0.9925) and 99.33% accuracy. [Full results](../nova/results/full/results_table.md)

**52. How do you compare the two leading models?** The paired bootstrap evaluates both prediction vectors on the same resampled test rows. The summary records the mean score difference and the fraction of draws that favor the leader. [Evaluation summary](../nova/results/full/summary_evaluate.md)

**53. What should you consult when choosing a model under a latency budget?** The F1 versus latency plot and its Pareto frontier show the trade-off. The per-class table shows how a faster option treats classes of interest. [Latency plot](../nova/results/full/figures/results/pareto.png)

## Extra analyses

**54. What do group Shapley values contribute?** They average a group's contribution to held-out macro-F1 over all inclusion orders. The contributions sum to the measured gain of the full set over the empty-set baseline for that experiment.

**55. Why compare the rule, TreeSHAP and permutation importance?** The approximate marker rule shows what an explicit mechanism can reproduce. TreeSHAP attributes tree scores to inputs. Permutation importance measures how disrupting a feature changes macro-F1.

**56. What does cleanlab flag?** It flags training records with labels that disagree strongly with grouped out-of-fold probabilities. Those records warrant review, and retraining tests how their removal affects held-out scores.

**57. How do you interpret the 2D maps?** UMAP shows local structure after projection. The nearest-neighbor overlap score describes separability in that fitted view. Category and country analyses help contextualize visible clusters.

**58. What do calibration, learning curves and country transfer test?** Calibration compares probability reliability before and after isotonic fitting. Learning curves show how score responds to training size. France-only training tests how performance changes across test-country groups.

## Limitations

**59. Which dataset limitations matter most?** OFF labels are rule-derived, ingredient information can be incomplete and the geographic mix can favor European and French products. A single snapshot and a capped stratified sample restrict generalization.

**60. Which experimental choices qualify the comparisons?** Classical gradient boosting uses a smaller final training sample. The marker reconstruction is an approximation. Pre-CV feature vocabularies can favor CV results slightly, and several diagnostics share one brand-disjoint holdout.
