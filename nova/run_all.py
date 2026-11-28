"""WHAT: Run the NOVA experiment and collect its summaries.
WHY: Completion markers allow reruns without repeating expensive stages.
INPUTS: Mode and optional step selectors. OUTPUTS: Run log and collected summaries.
RUN: python run_all.py --mode smoke
KEY DECISIONS:
- Import steps lazily so an import failure identifies its originating stage.
- Rebuild downstream artifacts when an upstream completion marker is newer.
"""

from contextlib import contextmanager, nullcontext
from importlib import import_module
import os
import traceback

import pandas as pd
from threadpoolctl import threadpool_limits

import config
from utils import Timer, cli_parser, log, save_table, seed_everything, write_summary, write_text

STEPS = {
    "data": ("data_download", "main", ()),
    "clean": ("data_clean", "main", ("data",)),
    "split": ("split", "make_split", ("clean",)),
    "eda": ("eda", "main", ("split", "data")),
    "features": ("features", "build_and_save", ("split",)),
    "tune_train": ("tune_train", "main", ("features",)),
    "pca": ("pca_experiment", "main", ("features",)),
    "dt": ("dt_analysis", "main", ("features", "tune_train")),
    "evaluate": ("evaluate_test", "main", ("features", "tune_train", "pca")),
    "groups": ("analysis_groups", "main", ("evaluate",)),
    "rule": ("analysis_rule", "main", ("evaluate",)),
    "explain": ("analysis_explain", "main", ("evaluate",)),
    "extra": ("analysis_extra", "main", ("evaluate",)),
}


@contextmanager
def _run_lock():
    """Protect shared pipeline outputs while a runner process is active."""
    path = config.MODELS_DIR / ".run.lock"
    with path.open("ab+") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise SystemExit("A NOVA pipeline run is already active in this workspace.") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SystemExit("A NOVA pipeline run is already active in this workspace.") from exc
            yield  # Closing the file releases the lock, including on failure.


def _markers(mode):
    """Return the required completion marker for each ordered pipeline stage."""
    return {
        "data": config.data_path("labelled.parquet"), "clean": config.data_path("clean.parquet"),
        "split": config.data_path(f"split_{mode}.json"), "features": config.data_path(f"matrices_{mode}.npz"),
        "evaluate": config.res_dir() / "results_table.csv",
        **{step: config.res_dir() / f"summary_{step}.md" for step in ("eda", "tune_train", "pca", "dt", "groups", "rule", "explain", "extra")},
    }


def _has_artifacts(step, marker):
    """Check that the marker and any required companion artifacts still exist."""
    if not marker.exists():
        return False
    if step == "features":
        return (config.mod_dir() / "feature_builder.joblib").exists()
    if step == "tune_train":
        from models import MODEL_NAMES

        return all((config.mod_dir() / f"{name}.joblib").exists() for name in [*MODEL_NAMES, "tfidf_logreg"])
    if step == "pca":
        return all((config.mod_dir() / f"{name}.joblib").exists() for name in ("logreg", "pca_logreg"))
    return True


def _is_current(step, markers):
    """Check completion and whether direct inputs changed since this stage ran."""
    marker = markers[step]
    if not _has_artifacts(step, marker):
        return False
    updated = marker.stat().st_mtime_ns
    return all(not markers[dependency].exists() or markers[dependency].stat().st_mtime_ns <= updated
               for dependency in STEPS[step][2])


def _data_summary(mode):
    """Write a mode-specific summary with source information where available."""
    if mode == "smoke":
        write_summary("data", ["Synthetic smoke data, generated from seed 42."])
    else:
        card = config.data_path("DATASET_CARD.md")
        if card.exists():
            write_summary("data", card.read_text(encoding="utf-8").splitlines()[2:])


def _collect(rows):
    """Write the run log and concatenate the available experiment summaries."""
    table = pd.DataFrame(rows, columns=["step", "status", "seconds"])
    save_table(table, "run_log")
    print(table.to_string(index=False), flush=True)
    folder = config.res_dir()
    paths = [folder / f"summary_{step}.md" for step in STEPS]
    paths.append(folder / "results_table.md")
    combined = [f"# NOVA {config.MODE} run", *(path.read_text(encoding="utf-8").strip() for path in paths if path.exists())]
    write_text(folder / "ALL_SUMMARIES.md", "\n\n".join(combined) + "\n")


def _run(mode, force, only, skip) -> int:
    """Execute selected stages in dependency order and return the process exit code."""
    markers = _markers(mode)
    incomplete = config.res_dir() / ".incomplete"
    rows = []
    for step, (module_name, method, _) in STEPS.items():
        if step in skip or (only and step not in only):
            rows.append((step, "skipped", 0.))
            continue
        marker = markers[step]
        pending = incomplete / step
        forced = step in force or "all" in force
        if not pending.exists() and not forced and _is_current(step, markers):
            if step == "data" and _older_than(config.res_dir() / "summary_data.md", marker):
                _data_summary(mode)
            if step == "clean" and _older_than(config.res_dir() / "cleaning_log.csv", config.data_path("cleaning_audit.json")):
                import_module("data_clean").publish_audit()
            log(step, "Skipping completed stage")
            rows.append((step, "skipped", 0.))
            continue
        if step == "data" and mode == "smoke":
            module_name = "synthetic"
        try:
            with Timer() as timing:
                log(step, "Starting")
                incomplete.mkdir(exist_ok=True)
                resume_since = None
                if step == "tune_train" and not forced and pending.exists():
                    resume_since = pending.stat().st_mtime_ns
                else:
                    pending.touch()
                function = getattr(import_module(module_name), method)
                threads = int(os.environ.get("NOVA_THREADS", "4" if mode == "smoke" else "-1"))
                limits = threadpool_limits(limits=threads) if threads > 0 else nullcontext()
                with limits:
                    if module_name == "data_download":
                        function(mode, force=True)
                    elif step == "tune_train":
                        function(mode, resume_since=resume_since)
                    else:
                        function(mode)
                if step == "data":
                    _data_summary(mode)
                if not marker.exists():
                    raise RuntimeError(f"Step did not publish its completion marker: {marker}")
                pending.unlink()
        except (Exception, SystemExit):
            traceback.print_exc()
            rows.append((step, "FAILED", timing.elapsed))
            log(step, f"Step {step} failed. See the traceback and {module_name}.py, then rerun the pipeline.")
            _collect(rows)
            return 1
        rows.append((step, "done", timing.elapsed))
        log(step, f"Finished in {timing.elapsed:.2f} s")
    _collect(rows)
    return 0


def _older_than(path, reference):
    """Check whether a cached summary is missing or older than its source."""
    return reference.exists() and (not path.exists() or path.stat().st_mtime_ns < reference.stat().st_mtime_ns)


def main(mode: str, force=(), only=(), skip=()) -> int:
    """Run the requested pipeline mode while holding the workspace run lock."""
    config.set_mode(mode)
    seed_everything()
    threads = int(os.environ.get("NOVA_THREADS", "4" if mode == "smoke" else "-1"))
    if threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("NUMBA_NUM_THREADS", str(threads))
    with _run_lock():
        return _run(mode, set(force), set(only), set(skip))


if __name__ == "__main__":
    parser = cli_parser(__doc__.splitlines()[0])
    parser.add_argument("--force", nargs="+", choices=[*STEPS, "all"], default=(), help="Rebuild named steps or all steps")
    parser.add_argument("--only", nargs="+", choices=STEPS, default=(), help="Select named steps")
    parser.add_argument("--skip", nargs="+", choices=STEPS, default=(), help="Skip named steps")
    args = parser.parse_args()
    raise SystemExit(main(args.mode, args.force, args.only, args.skip))
