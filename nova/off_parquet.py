"""WHAT: Normalize the publisher's alternate Parquet export.
WHY: The public CSV and Parquet exports offer alternate paths to OFF products.
INPUTS: A local official food.parquet snapshot. OUTPUTS: Canonical labelled Parquet.
RUN: Set NOVA_OFF_PARQUET and run data_download.py --mode fast.
KEY DECISIONS:
- Project the needed columns and convert translations and tags in bounded batches.
- Keep each product's primary-language text when available and use as-sold nutrients.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import config
from utils import log

NUTRIENT_NAMES = {col.removesuffix("_100g").replace("_", "-"): col
                  for col in [*config.NUTRIENTS, "sodium_100g"]}
NUMBER_COLS = {"additives_n", "completeness", "unique_scans_n"}
TRANSLATIONS = {"product_name", "ingredients_text"}


def _choose_text(variants, language):
    """Choose the product's primary text, then English, then the first usable variation."""
    valid = [(entry.get("lang"), entry["text"]) for entry in variants or () if entry and entry.get("text")]
    for preferred in (language, "en"):
        for variant, text in valid:
            if variant == preferred:
                return text
    return valid[0][1] if valid else None


def _nutrients(column) -> dict:
    """Extract the selected standardized per-100 g values from nested nutriments."""
    values = {name: np.full(len(column), np.nan) for name in NUTRIENT_NAMES.values()}
    for index, entries in enumerate(column.to_pylist()):
        for entry in entries or ():
            if not entry:
                continue
            col = NUTRIENT_NAMES.get(entry.get("name"))
            value = entry.get("100g")
            if col is not None and value is not None and np.isfinite(value):
                values[col][index] = value
    return {name: pa.array(array, from_pandas=True) for name, array in values.items()}


def extract_products(path: Path, output: Path) -> tuple[Counter, list[str], int]:
    """Filter labels and normalize the publisher export into the CSV pipeline's schema."""
    source = pq.ParquetFile(path)
    available = set(source.schema_arrow.names)
    missing = {"code", "nova_group", "nutriments"} - available
    if missing:
        raise ValueError(f"OFF Parquet is missing required fields: {', '.join(sorted(missing))}")
    optional = [config.canonical(col) for col in config.WANTED_COLUMNS]
    copied = [col for col in optional if col in available and col not in NUTRIENT_NAMES.values()]
    columns = copied + list(NUTRIENT_NAMES.values())
    projected = copied + [col for col in ("nutriments", "lang") if col in available]
    log("data", f"Publisher Parquet projection omits unavailable fields: {', '.join(sorted(set(optional) - set(columns))) or 'none'}")
    numeric = NUMBER_COLS | set(NUTRIENT_NAMES.values())
    schema = pa.schema([(col, pa.int64() if col == "nova_group" else pa.float64() if col in numeric else pa.string())
                        for col in columns])
    valid = pa.array([1, 2, 3, 4], type=source.schema_arrow.field("nova_group").type)
    counts = Counter()
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for number, batch in enumerate(source.iter_batches(batch_size=30_000, columns=projected), 1):
            batch = batch.filter(pc.is_in(batch["nova_group"], value_set=valid))
            if len(batch) == 0:
                continue
            languages = batch["lang"].to_pylist() if "lang" in projected else [None] * len(batch)
            arrays = _nutrients(batch["nutriments"])
            for col in copied:
                values = batch[col]
                if col in config.TAG_COLS and (pa.types.is_list(values.type) or pa.types.is_large_list(values.type)):
                    values = pc.binary_join(values, ",")
                    values = pc.if_else(pc.equal(values, ""), None, values)
                elif col in TRANSLATIONS and (pa.types.is_list(values.type) or pa.types.is_large_list(values.type)):
                    values = pa.array([_choose_text(variants, language) for variants, language in zip(values.to_pylist(), languages)],
                                      type=pa.string())
                arrays[col] = pc.cast(values, schema.field(col).type)
            writer.write_table(pa.Table.from_arrays([arrays[col] for col in columns], schema=schema))
            counts.update(arrays["nova_group"].to_pylist())
            if number % 10 == 0:
                log("data", f"Parquet batch {number}: {sum(counts.values()):,} labelled products kept")
    if not counts:
        raise ValueError("OFF Parquet contains no rows with NOVA labels 1–4")
    return counts, columns, source.metadata.num_rows
