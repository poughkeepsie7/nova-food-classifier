"""WHAT: Download and extract NOVA-labelled Open Food Facts products.
WHY: The source export includes unlabelled products and unrelated fields.
INPUTS: OFF gzipped TSV. OUTPUTS: labelled.parquet and DATASET_CARD.md.
RUN: python data_download.py --mode fast
KEY DECISIONS:
- Stream the download and convert bounded batches directly to Parquet.
- Preserve leading zeroes in barcodes by reading source fields as text.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import os
from pathlib import Path


import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tqdm import tqdm


import config
from utils import atomic_path, cli_parser, log, seed_everything, write_text


def _download(path: Path) -> None:
    """Stream the raw export and publish it after a complete transfer."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with requests.get(config.OFF_CSV_URL, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        length = response.headers.get("Content-Length")
        expected = int(length) if length and not response.headers.get("Content-Encoding") else None
        with part.open("wb") as stream, tqdm(total=expected, unit="B", unit_scale=True, desc="OFF export download") as bar:
            for block in response.iter_content(chunk_size=1024 * 1024):
                stream.write(block)
                bar.update(len(block))
            if expected is not None and bar.n != expected:
                raise OSError(f"Incomplete download: expected {expected:,} bytes, received {bar.n:,}")
    with part.open("rb") as stream:
        if stream.read(2) != b"\x1f\x8b":
            raise OSError("The downloaded export is not a gzip archive")
    part.replace(path)


def _extract(raw: Path, output: Path, card: Path) -> None:
    """Filter and convert source batches, recording counts and provenance."""
    options = dict(sep="\t", quoting=csv.QUOTE_NONE, encoding="utf-8", encoding_errors="replace")
    header = set(pd.read_csv(raw, nrows=0, **options).columns)
    numeric = {*config.NUTRIENTS, "sodium_100g", "additives_n", "completeness", "unique_scans_n"}
    present = [col if col in header else config.canonical(col) for col in config.WANTED_COLUMNS]
    present = [col for col in present if col in header]
    columns = [config.canonical(col) for col in present]
    missing = set(map(config.canonical, config.WANTED_COLUMNS)) - set(columns)
    required = {"code", "nova_group"} & missing
    if required:
        raise ValueError(f"OFF export is missing required columns: {', '.join(sorted(required))}")
    if len(set(columns) & (set(config.NUTRIENTS) | {"sodium_100g"})) < 4:
        raise ValueError("OFF export must provide at least four nutrient columns")
    if missing:
        log("data", f"Missing optional columns: {', '.join(sorted(missing))}")
    schema = pa.schema([(col, pa.int64() if col == "nova_group" else pa.float64() if col in numeric else pa.string())
                        for col in columns])
    counts = Counter()
    with atomic_path(output) as temp:
        with pq.ParquetWriter(temp, schema) as writer:
            batches = pd.read_csv(raw, usecols=present, dtype=str, chunksize=200_000,
                                  on_bad_lines="skip", low_memory=False, **options)
            for number, batch in enumerate(batches, 1):
                labels = pd.to_numeric(batch["nova_group"], errors="coerce")
                valid = labels.isin([1, 2, 3, 4])
                batch = batch.loc[valid].rename(columns=config.canonical).loc[:, columns]
                batch["nova_group"] = labels[valid].astype("int64")
                for col in numeric.intersection(columns):
                    values = pd.to_numeric(batch[col], errors="coerce").astype(float)
                    batch[col] = values.where(np.isfinite(values))
                counts.update(batch["nova_group"])
                if len(batch):
                    writer.write_table(pa.Table.from_pandas(batch, schema=schema, preserve_index=False))
                log("data", f"Chunk {number}: {sum(counts.values()):,} labelled products kept")
        if not counts:
            raise ValueError("OFF export contains no rows with NOVA labels 1–4")
        _write_card(raw, card, config.OFF_CSV_URL, counts, columns)


def _write_card(raw, card, source, counts, columns, source_rows=None):
    """Record source identity, extraction scope and label counts beside the artifacts."""
    downloaded = datetime.fromtimestamp(raw.stat().st_mtime, tz=timezone.utc).isoformat()
    scope = f"- Source rows: {source_rows:,}\n" if source_rows is not None else ""
    write_text(card, "# Open Food Facts dataset card\n\n"
               f"- Source: {source}\n"
               "- Licence: Open Database License (ODbL) for the database, Database Contents License (DbCL) "
               "for contents, and CC BY-SA for images.\n"
               f"- Download date (file mtime, UTC): {downloaded}\n"
               + scope
               + f"- Labelled rows: {sum(counts.values()):,}\n"
               + "".join(f"- NOVA {i}: {counts[i]:,}\n" for i in range(1, 5))
               + f"- Columns: {', '.join(columns)}\n\n"
               "Products are crowd-sourced via the Open Food Facts app and website. OFF derives NOVA groups "
               "from ingredient, additive and category markers when product information supports a label.\n")


def main(mode: str, force: bool = False) -> None:
    """Prepare the real-data Parquet file, reusing an existing raw download."""
    config.set_mode(mode)
    seed_everything()
    if mode == "smoke":
        raise ValueError("Use synthetic.py to prepare smoke data")
    output = config.data_path("labelled.parquet")
    if output.exists() and not force:
        log("data", f"Reusing {output}")
        return
    parquet_path = os.environ.get("NOVA_OFF_PARQUET")
    card = config.data_path("DATASET_CARD.md")
    if parquet_path:
        from off_parquet import extract_products

        raw = Path(parquet_path).expanduser().resolve()
        source = os.environ.get("NOVA_OFF_PARQUET_URL") or raw.as_uri()
        with atomic_path(output) as temp:
            counts, columns, source_rows = extract_products(raw, temp)
            _write_card(raw, card, source, counts, columns, source_rows)
        log("data", f"Prepared {sum(counts.values()):,} labelled products from the publisher Parquet")
        return
    raw = config.DATA_DIR / "raw" / "off_products.csv.gz"
    try:
        _download(raw)
    except (requests.RequestException, OSError) as exc:
        raise SystemExit(f"Download the file manually from {config.OFF_CSV_URL} and place it at {raw}, then rerun.\n{exc}") from exc
    _extract(raw, output, card)


if __name__ == "__main__":
    parser = cli_parser(__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="Re-extract the existing raw export")
    args = parser.parse_args()
    main(args.mode, args.force)
