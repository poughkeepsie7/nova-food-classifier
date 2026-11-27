# Topic 1: Prediction of NOVA Group

This repository contains the team's workflow for preparing Open Food Facts (OFF)
product data and predicting the labeled NOVA group (1-4). Raw data is not stored
in Git. See [`data/README.md`](data/README.md) for dataset provenance notes.

## Local setup

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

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

## Report checklist

Use the required report PDF to cover exploratory analysis; cleaning and
preprocessing decisions with reasons; train/test split design; feature
engineering; model setup and tuning; results; extra analysis; and limitations.
Keep the generated summary and a human-readable cleaning rationale to support
those sections.
