# Historical cleaning and preprocessing decision log

This log documents the initial `src/topic1/` workflow. The submitted `nova/` experiment has a separate [cleaning audit](../submission/full/cleaning_log.csv) and [methodology report](NOVA_report.md).

This log distinguishes implemented rules from decisions that require inspection
of the actual export. Fill in row counts from `data/processed/cleaning_summary.json`.

| Stage | Current rule | Reason | Evidence/status |
|---|---|---|---|
| Target eligibility | Keep only rows with a numeric NOVA group in 1-4; do not impute missing/invalid labels. | Supervised labels must be known; inventing target labels would contaminate evaluation. | Implemented; row counts pending the OFF export. |
| Candidate fields | Retain only available candidate fields listed in `src/topic1/cleaning.py`, plus the target and barcode. | Avoid carrying every wide OFF field into later analysis by default. Confirm feature availability at prediction time with the team. | Provisional pending export and assignment instructions. |
| Numeric parsing | Coerce configured numeric predictors to numeric; malformed values become missing. | Numeric models require numeric values, and coercion makes malformed entries measurable. | Implemented; counts recorded in summary. |
| Text normalization | Strip surrounding whitespace; convert empty product/ingredient/category strings to missing. | Avoid treating blank strings as meaningful categories or text. | Implemented. |
| Duplicate products | In CSV/TSV exports, keep the first valid-label row for each non-empty barcode during the full-file scan; rows without a barcode are retained. | Prevent duplicate products from crossing the train/test boundary without loading the full export. | Implemented; full-file duplicate row/group counts are recorded. If duplicate rows have conflicting NOVA labels, the first valid-label row wins and should be reviewed. |
| Missing predictor values | Do not fill in this cleaning step. | Imputer statistics must be learned only from training data. | Imputation is deferred to a model pipeline. |
| Encoding/scaling/selection | Not performed before the split. | Prevent leakage from test data into preprocessing. | Deferred to model pipeline. |
| Split | 80/20 stratified random holdout, seed 42. | Preserve approximate NOVA class proportions for a first reproducible holdout. | Implemented as a provisional default. Neither assignment handout specifies a test fraction or split method; agree on this with the team. |
| Large-export handling | Scan selected columns in chunks and uniformly reservoir-sample up to 100,000 valid labeled rows with seed 42. | The complete OFF export is too wide to load at once on many laptops. Uniform row sampling retains approximate source class proportions. | Implemented as a resource-driven default. Neither assignment handout specifies a sample size; team should decide whether to retain this cap or use more data. |

## Record after running on the real export

- Source filename: `en.openfoodfacts.org.products.csv.gz`; source download date and OFF export URL still need to be recorded by the downloader.
- Full source rows scanned: 4,929,745.
- Rows without a usable NOVA 1-4 label: 3,737,851.
- Valid labeled source rows: 1,191,894; unique labeled rows after barcode de-duplication: 1,191,873 (21 duplicate rows skipped).
- Full unique labeled NOVA counts: group 1 = 143,144; group 2 = 68,739; group 3 = 220,742; group 4 = 759,248.
- Modeling/EDA sample: 100,000 unique labeled rows, uniformly sampled with seed 42. Sample group counts: 1 = 11,961; 2 = 5,831; 3 = 18,439; 4 = 63,769.
- Holdout: stratified 80/20, seed 42; 80,000 train rows and 20,000 test rows.
- Sample feature missingness: product name 2.49%; ingredients 4.59%; categories 10.59%; additives 4.59%; energy 9.91%; fat 9.93%; saturated fat 14.62%; carbohydrates 10.02%; sugars 12.10%; fiber 31.48%; proteins 9.98%; salt and sodium 12.03% each.
- The label distribution is imbalanced (about 63.8% of the labeled sample is NOVA 4 and 5.8% is NOVA 2). Use per-class metrics and do not rebalance the test set.
- No invalid-target rows were present in the already-filtered random sample; full-file removal counts are shown above.
- Out-of-range nutrition values have not yet been audited; missing-value handling remains deferred to training-only model pipelines.
