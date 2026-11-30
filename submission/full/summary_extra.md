## extra

- cleanlab flagged 121/40,000 tuning products (0.3%). Test macro-F1 0.9911 → 0.9911.
- Ingredient text is present for 95.3% of training products.
- lightgbm isotonic calibration on 24,000 held-out training products changed test ECE 0.0031 → 0.0142, macro-F1 0.9910 → 0.9904.
- UMAP embedding 15-NN CV accuracy: nutrition 0.6791, all 0.7831. Both maps were fitted on the plotted sample before scoring neighborhood overlap.
- Learning-curve test macro-F1 at 5% and 100% of train: decision_tree 0.9272 → 0.9672, lightgbm 0.9722 → 0.9911, random_forest 0.9467 → 0.9710.
- LightGBM macro-F1 was 0.9911 with a brand-grouped split and 0.9914 with a random split. The random split shared 6,647 brands across train and test.
- France-trained LightGBM macro-F1: France 0.9908, non-France 0.9794. Excluded 123 test products with missing country from both groups.
