"""WHAT: Provide reproducible sampling, timing and artifact writers.
WHY: Shared helpers keep experiment outputs consistent across steps.
INPUTS: In-memory data. OUTPUTS: Tables, figures, JSON and Markdown.
RUN: Import from a pipeline script.
KEY DECISIONS:
- Publish each artifact only after its writer finishes successfully.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd

import config

matplotlib.use("Agg")


def cli_parser(description: str) -> argparse.ArgumentParser:
    """Return a command-line parser with the shared mode option."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=config.MODE_CFG, default="fast")
    return parser


def seed_everything(seed: int = config.SEED) -> None:
    """Initialize Python and NumPy's legacy random generators."""
    random.seed(seed)
    np.random.seed(seed)


class Timer:
    """Measure elapsed wall time for a block of work."""

    def __enter__(self):
        """Start timing and return this timer."""
        self.start = perf_counter()
        return self

    def __exit__(self, *_):
        """Record elapsed seconds even if the measured block raises."""
        self.elapsed = perf_counter() - self.start


@contextmanager
def atomic_path(path):
    """Yield a sibling temporary path and replace the destination on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temp = Path(temp)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _json_default(value):
    """Translate NumPy and pathlib values to JSON-compatible objects."""
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def save_json(obj, path) -> None:
    """Write a JSON object, accepting NumPy scalars, arrays and paths."""
    write_text(path, json.dumps(obj, indent=2, default=_json_default) + "\n")


def load_json(path) -> dict:
    """Return the JSON object stored at path."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path, content: str) -> Path:
    """Atomically write UTF-8 text and return its path."""
    with atomic_path(path) as temp:
        temp.write_text(content, encoding="utf-8")
    return Path(path)


def save_fig(fig, area: str, name: str) -> Path:
    """Save a figure in the current mode and release its plotting resources."""
    from matplotlib import pyplot as plt

    path = config.fig_dir(area) / f"{name}.png"
    try:
        with atomic_path(path) as temp:
            fig.savefig(temp, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def save_table(df: pd.DataFrame, name: str, markdown: bool = False) -> Path:
    """Write a CSV and optionally a four-decimal Markdown view."""
    path = config.res_dir() / f"{name}.csv"
    if markdown:
        write_text(path.with_suffix(".md"), df.to_markdown(index=False, floatfmt=".4f") + "\n")
    with atomic_path(path) as temp:
        df.to_csv(temp, index=False)
    return path


def write_summary(step: str, lines: list[str]) -> Path:
    """Write a titled Markdown summary and return its path."""
    return write_text(config.res_dir() / f"summary_{step}.md", f"## {step}\n\n" + "\n".join(lines) + "\n")


def log(step: str, msg: str) -> None:
    """Print a timestamped progress message immediately."""
    message = f"[{datetime.now():%H:%M:%S}][{step}] {msg}"
    encoding = sys.stdout.encoding or "utf-8"
    print(message.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)


def stratified_sample(df, n: int, label_col: str = "nova_group", seed: int = config.SEED) -> pd.DataFrame:
    """Sample exactly n rows using proportional class quotas and a fixed seed."""
    if len(df) <= n:
        return df
    if n < 0:
        raise ValueError("Sample size must be nonnegative")
    groups = df.groupby(label_col, sort=False, dropna=False, observed=True).indices
    parts = list(groups.values())
    quotas = np.array([len(part) for part in parts]) * (n / len(df))
    counts = np.floor(quotas).astype(int)
    counts[np.argsort(-(quotas - counts), kind="stable")[:n - counts.sum()]] += 1
    rng = np.random.default_rng(seed)
    selected = np.concatenate([rng.choice(part, size=count, replace=False) for part, count in zip(parts, counts)])
    return df.iloc[rng.permutation(selected)]


def sample_indices(y, n: int) -> np.ndarray:
    """Return stratified row positions for an array of labels."""
    return stratified_sample(pd.DataFrame({"nova_group": y}), n).index.to_numpy()


def split_tags(s) -> list[str]:
    """Split a comma-separated tag string, ignoring blanks and missing values."""
    return [tag for item in s.split(",") if (tag := item.strip())] if isinstance(s, str) else []


def ingredient_count_bins(counts: pd.Series) -> pd.Series:
    """Bin ingredient counts and preserve an explicit missing category."""
    return (pd.cut(counts, [-1, 0, 2, 5, 10, 20, np.inf], labels=["0", "1–2", "3–5", "6–10", "11–20", ">20"])
            .cat.add_categories(["Missing"]).fillna("Missing"))
