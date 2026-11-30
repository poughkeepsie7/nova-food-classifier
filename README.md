# NOVA group prediction

The pipeline in `nova/` predicts the four NOVA groups that are recorded by Open Food Facts. It compares tabular and ingredient-text models on a brand-disjoint test split and measures how much label information can be recovered from nutrition, additives, ingredients, categories and metadata.

The course instructor confirmed a five-student team for this project.

## Interactive dashboard

From the repository root, start the local app with `python nova/app.py` and open [the dashboard](http://127.0.0.1:8501). On this project's Windows setup, use `& .\.venv\Scripts\python.exe nova/app.py`.

The dashboard reads the published benchmark on a fresh clone using Python's standard library. Select any of the 13 models to see its confusion matrix, ROC curves, per-group metrics, timings, bundle size, and errors on matching product slices. The CSV and report are available in the app.

Live ingredient prediction uses the full-run `tfidf_logreg.joblib` bundle at `nova/models/full/` and the dependencies in `nova/requirements.txt`. Use the saved bundle from the completed run if it is available. The results dashboard also works independently on machines without a copy of that bundle.

## Full-run results

Trained on 120,000 products and evaluated on 30,000 held-out products from disjoint brands. The table shows the five highest-scoring models and the majority baseline.

| Model                  |   Macro-F1 |   Accuracy |    QWK |   Inference ms / 1k |
|:-----------------------|-----------:|-----------:|-------:|--------------------:|
| lightgbm               |     0.9911 |     0.9933 | 0.9918 |             30.6641 |
| xgboost                |     0.9901 |     0.9926 | 0.9908 |             12.2371 |
| catboost               |     0.9875 |     0.9908 | 0.9885 |              1.7141 |
| logreg                 |     0.9874 |     0.9916 | 0.9880 |              6.3946 |
| hist_gradient_boosting |     0.9843 |     0.9893 | 0.9875 |             21.9630 |
| majority               |     0.1951 |     0.6401 | 0.0000 |              0.0095 |

The source is the checksum-verified Open Food Facts Parquet revision acquired November 27, 2026 at 21:38 UTC. The local fast run took about 42 minutes. The full run logged about 5¼ hours across its initial launch and resumed execution. [Pinned export](https://huggingface.co/datasets/openfoodfacts/product-database/resolve/e49264ae39d1fb35f7abbc4915dbe715af06345b/food.parquet) · [Dataset card](submission/DATASET_CARD.md) · [Project report](docs/NOVA_report.md) · [Report PDF](output/pdf/NOVA_report.pdf) · [Full results](submission/full/results_table.csv)

[Study guide (HTML)](docs/NOVA_study_guide.html) · [Study guide (Markdown)](docs/NOVA_study_guide.md) · [Pipeline walkthrough](docs/NOVA_walkthrough.md) · [60-question viva guide](docs/NOVA_viva_guide.md)

## Run the pipeline

Run these commands from the repository root in PowerShell.

```powershell
$novaPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
if (-not (Test-Path .venv)) { & $novaPython -m venv --system-site-packages .venv }
& .\.venv\Scripts\python.exe -m pip install -r nova/requirements.txt
& .\.venv\Scripts\python.exe nova/run_all.py --mode smoke
& .\.venv\Scripts\python.exe nova/run_all.py --mode fast
& .\.venv\Scripts\python.exe nova/run_all.py --mode full
```

On another machine, use a Python 3.10 or newer interpreter and its virtual environment. In Colab, clone or upload the repository, then run `%pip install -r nova/requirements.txt` and `!python nova/run_all.py --mode smoke` from the repository root. Switch to `fast` and then `full` after the preceding mode completes. Set `NOVA_DATA_DIR` to a folder on mounted Drive to keep the download and prepared data across sessions.

| Mode | Input | Row cap | Approximate runtime |
| --- | --- | ---: | --- |
| `smoke` | Generated products | 5,000 | A few minutes |
| `fast` | Open Food Facts export | 30,000 | Tens of minutes or longer |
| `full` | Open Food Facts export | 150,000 | Several hours or longer |

The first real-data run downloads the compressed export. Later real-data modes reuse the same labelled and cleaned snapshot. Set `NOVA_DATA_DIR` to store the snapshot elsewhere, or place a manual download at `nova/data/raw/off_products.csv.gz` with the default settings. The generated `DATASET_CARD.md` records the source, file timestamp, licence and labelled row counts. The database is distributed under ODbL, its contents under DbCL, and product images under CC BY-SA. [Open Food Facts export fields](https://github.com/openfoodfacts/openfoodfacts-server/blob/main/html/data-fields.txt) · [Open Food Facts licence](https://openfoodfacts.github.io/documentation/docs/Product-Opener/api/tutorials/license-be-on-the-legal-side/)

If the CSV endpoint is unavailable, set `NOVA_OFF_PARQUET` to the local publisher `food.parquet` snapshot and `NOVA_OFF_PARQUET_URL` to its pinned source URL. The pipeline reads the publisher's per-100 g fields, keeps primary-language ingredients when available, and leaves absent optional fields missing. The dataset card identifies the export used for the run. [Open Food Facts Parquet export](https://huggingface.co/datasets/openfoodfacts/product-database)

Run the same command to resume. Use `--force <step>` to rebuild a stage, `--force all` for the full pipeline, `--only <steps>` to select specific stages, or `--skip <steps>` to omit them. Stage names and examples of accepted flags are available through `--help`. `NOVA_THREADS` controls model and numerical library parallelism when set to a positive integer. Smoke mode defaults to four threads.

## Results and files

The submission includes **B. Data and Prediction Visualization**, **C. Model Efficiency**, and **E. Error Analysis** across all 13 saved models. [Submission index](submission/README.md)

Start with `nova/results/<mode>/ALL_SUMMARIES.md`, then open `results_table.csv` for model metrics, `per_class_metrics.csv` for class-specific scores, `run_log.csv` for timings and `figures/` for plots. Trained bundles are in `nova/models/<mode>/`. Smoke scores describe generated data. Use the `full` results for the project report and headline results.

| File | Purpose |
| --- | --- |
| `nova/run_all.py` | Run and resume the experiment |
| `nova/config.py` | Define paths, seeds and mode budgets |
| `nova/utils.py` | Share sampling, logging and artifact writers |
| `nova/requirements.txt` | Declare pipeline dependencies |
| `nova/synthetic.py` | Generate the smoke dataset |
| `nova/data_download.py` | Download the source and extract labelled products |
| `nova/off_parquet.py` | Normalize the alternate publisher Parquet schema |
| `nova/data_clean.py` | Clean records and audit preprocessing |
| `nova/split.py` | Save brand-disjoint train and test barcodes |
| `nova/eda.py` | Profile training data and screen label proxies |
| `nova/features.py` | Build dense tabular features and sparse TF-IDF inputs |
| `nova/metrics.py` | Compute class, ordinal, calibration and bootstrap metrics |
| `nova/models.py` | Construct estimators and align probability outputs |
| `nova/tune_train.py` | Tune and fit baselines, trees, boosting and text models |
| `nova/pca_experiment.py` | Compare logistic regression with and without PCA |
| `nova/dt_analysis.py` | Analyze tree depth, pruning and rules |
| `nova/evaluate_test.py` | Rank and compare models on held-out products |
| `nova/analysis_groups.py` | Measure group recoverability, ablations and Shapley values |
| `nova/analysis_rule.py` | Reconstruct an approximate marker rule and compare errors |
| `nova/analysis_explain.py` | Generate SHAP, permutation and subgroup error diagnostics |
| `nova/analysis_extra.py` | Analyze label quality, calibration, embeddings and generalization |
| `nova/publish_results.py` | Replay saved full-run models and publish aggregate comparisons |
| `nova/app.py` and `nova/web/` | Browse the published benchmark and predict from ingredient text |

OFF NOVA labels are rule-derived. Models with ingredient and additive features can recover parts of that rule. LightGBM scored 0.9911 macro-F1 with all inputs and 0.9903 after removing the metadata group, which includes OFF record completeness and scan counts. The reduced model still uses OFF category and ingredient tags. Tag vocabularies, brand frequencies, and TF-IDF were fitted on all training rows before grouped cross-validation. This can affect tuning scores because validation rows influence those features. The brand-disjoint test rows were excluded from fitting and tuning. [Ablation table](submission/full/group_ablation.csv) · [Methodology and limitations](docs/NOVA_report.md#9-limitations)

## Historical topic workflow

The initial `src/topic1/` workflow was used for exploratory work on an 80/20
random split of up to 100,000 products. The submitted experiment uses `nova/`
and a brand-grouped split of 150,000 products. See [the historical data notes](data/README.md)
for the initial workflow's inputs.

Place one OFF CSV/TSV/Parquet export in `data/raw/`. The cleaner autodetects
`nova_group` and `code` when present. Then run:

```powershell
python -m src.topic1.cleaning
```

Or specify the export and field names explicitly:

```powershell
python -m src.topic1.cleaning --input data/raw/off_export.tsv --target nova_group --barcode code
```

The script writes `labeled_clean.csv`, stratified `train.csv` and `test.csv`,
`cleaning_summary.json`, and `missingness.csv` under `data/processed/`. These
generated data files are ignored by Git. Defaults are an 80/20 stratified split
and random seed 42; coordinate these with the team and assignment handout.

After cleaning, generate the initial EDA tables and figures:

```powershell
python -m src.topic1.exploration
```

The outline for the team's required report sections is in
[`docs/report_outline.md`](docs/report_outline.md).

The full compressed OFF export is wide and large. The cleaner reads only relevant
columns in chunks, skips duplicate labeled barcodes, and takes a reproducible
uniform random sample of up to 100,000 unique valid-label rows by default. This
makes the workflow laptop-friendly while keeping approximate class proportions.
Change the cap with `--sample-size N`; report the cap and sample method.

The script only performs data-dependent operations that do not estimate
imputation or encoding values: target validation, numeric parsing, basic text
normalization, and exact-barcode duplicate removal. Fit imputers, encoders,
scalers, feature selection, and any resampling on the training data only, inside
the eventual modeling pipeline. Review all cleaning choices against the team's
assignment instructions before treating them as final.


