# NOVA benchmark submission

The full run used a stratified sample of 150,000 Open Food Facts products, with 120,000 for training and 30,000 for a brand-disjoint holdout. The course instructor confirmed a five-student team. The benchmark evidence and dashboard use the completed run.

| Deliverable | Location |
| --- | --- |
| Project report | [PDF](../output/pdf/NOVA_report.pdf) and [Markdown](../docs/NOVA_report.md) |
| Dataset and cleaning | [Dataset card](DATASET_CARD.md), [cleaning audit](full/cleaning_log.csv), [split counts](full/split_summary.csv) |
| Complete benchmark | [All model metrics](full/results_table.csv), [per-class metrics](full/per_class_metrics.csv), [confusion matrices](full/figures/confusion/), [ROC curves](full/figures/roc/) |
| B. Data and Prediction Visualization | [Training class distribution](full/figures/eda/class_distribution.png), [missingness by class](full/figures/eda/missingness_by_class.png), [recall by group across models](full/figures/comparison/recall_by_class.png) |
| C. Model Efficiency | [Fit rows, timings, and asset sizes](full/model_efficiency.csv), [F1 versus latency](full/figures/results/pareto.png), [asset sizes](full/figures/comparison/model_sizes.png) |
| E. Error Analysis | [Dominant error pairs](full/error_summary.csv), [matched error slices and class support](full/error_slices.csv), [errors by ingredient text availability](full/figures/comparison/errors_by_ingredient_text.png) |
| Supplementary analyses | [Ablation](full/group_ablation.csv), [group Shapley values](full/group_shapley.csv), [all full-run summaries](full/ALL_SUMMARIES.md) |
| Interactive UI | [Startup and usage](../README.md#interactive-dashboard) |

The comparison uses the same held-out ordering for all 13 bundles. The publisher script checks each replay against the original confusion matrix. Model timings are the original local measurements, with inference measured after feature preparation. Saved asset size includes the shared tabular feature builder where applicable. The error slices give the denominator, number of errors, rate, and true class counts by primary country, ingredient count, and ingredient text availability.

This directory contains aggregate results. Product-level diagnostics, raw data, matrices, and fitted bundles remain in the ignored runtime directories. To refresh aggregate files using the completed full run, run `python nova/publish_results.py` from the root with the pipeline environment. It loads the existing model bundles and performs inference.
