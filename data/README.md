## Open Food Facts source data

Put the team's downloaded OFF CSV, TSV, or Parquet export in `data/raw/` locally.
Do not commit the export or generated datasets. The source filename, download
date, export version/scope (for example, country or category filters), and
download URL should be recorded here by the person who obtained the data.

The cleaner expects a NOVA target column (`nova_group` by default) and uses
`code` as the barcode identifier when available. It selects the available
candidate predictors defined in `src/topic1/cleaning.py`; the generated
`cleaning_summary.json` records exactly which fields were found and used.

Open Food Facts data is community-contributed and is published under the Open
Database License (ODbL). Follow OFF's attribution and share-alike requirements
for any redistributed database or derived database. Keep the dataset source and
license attribution with the final report and repository documentation.

The raw export is not present in this checkout yet. Once it is added, run the
cleaning command in the repository README and review the summary and missingness
output before finalizing preprocessing decisions.
