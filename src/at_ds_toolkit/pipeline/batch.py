"""The experiment batch: every experiment settings file of a folder run one after another, a failure stopping none."""

import time
import traceback
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..eda.pandas_eda._helpers import ALL_ROWS
from .evaluation import BEFORE_CALIBRATION
from .experiment import run_experiment
from .record import log_line, write_traceback
from .settings import resolve_experiment_settings
from .tuning import random_search

# The file the batch saves its closing table as, in the records folder.
BATCH_FILE = "batch.csv"


def run_batch(
    path: str | Path,
    df: pd.DataFrame,
    records_folder: str | Path,
    git_commit: str | None = None,
    tuner: Callable = random_search,
) -> pd.DataFrame:
    """Run the experiment of each settings file at ``path`` on the rows of ``df``, then print, save and return the closing table.

    ``path`` is one experiment settings file, or a folder whose ``.yaml``
    files are each one, a base file among them. They are run one at a time,
    in name order, each resolved with ``resolve_experiment_settings`` and run
    with ``run_experiment`` into its own record folder in ``records_folder``,
    named for its settings file without ``.yaml``. ``git_commit`` and
    ``tuner`` are passed to each experiment: ``tuner`` is the plain random
    search unless another is given, such as Snowflake's tuner.

    An experiment that raises, a settings file that fails the check of
    settings among them, is failed: its record folder holds the traceback as
    ``traceback.txt`` and a last log line naming the error, and the batch
    moves on to the next settings file.

    The closing table, printed, saved as ``batch.csv`` in ``records_folder``
    and returned, has a row per settings file, in the order run:

    - ``settings_file``: the settings file's name
    - ``status``: ``finished`` or ``failed``
    - ``main_metric``: the ``main_metric`` setting, missing when failed
    - ``validation_value``: the main metric on all the validation rows, before any calibration, missing when failed
    - ``run_time_seconds``: the seconds the experiment took, to a tenth of a second
    - ``error``: the first line of the error, missing when finished

    Before any experiment, a ValueError stops the batch when there is no
    settings file or folder at ``path``, when the folder holds no ``.yaml``
    file, or when ``records_folder`` already holds files: each batch writes
    into a new or empty folder, so no record mixes with an earlier one.
    """
    records_folder = Path(records_folder)
    settings_files = _settings_files(Path(path))
    if records_folder.is_dir() and any(records_folder.iterdir()):
        raise ValueError(f"Records folder {records_folder} already holds files: give each batch a new one.")
    records_folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, settings_file in enumerate(settings_files, start=1):
        print(f"Experiment {number} of {len(settings_files)}: {settings_file.name}")
        rows.append(_run_one(settings_file, df, records_folder / settings_file.stem, git_commit, tuner))
    table = pd.DataFrame(rows)
    table.to_csv(records_folder / BATCH_FILE, index=False)
    print(table.to_string(index=False))
    return table


def _settings_files(path: Path) -> list[Path]:
    """The experiment settings files at ``path``: the file itself, or every ``.yaml`` file of the folder, in name order.

    A path with nothing at it, or a folder with no ``.yaml`` file, raises a
    ValueError.
    """
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"No settings file or folder at {path}.")
    settings_files = sorted(path.glob("*.yaml"))
    if not settings_files:
        raise ValueError(f"Folder {path} holds no experiment settings file (a .yaml file).")
    return settings_files


def _run_one(settings_file: Path, df: pd.DataFrame, record: Path, git_commit: str | None, tuner: Callable) -> dict:
    """Run the experiment of one settings file into ``record``, and return its row of the closing table.

    Any error is caught: the traceback is written into the record and its
    first line logged, so the batch goes on.
    """
    started = time.perf_counter()
    main_metric, validation_value, error = None, float("nan"), None
    try:
        settings = resolve_experiment_settings(settings_file)
        metrics = run_experiment(settings, df, record, git_commit, tuner)
        main_metric = settings["main_metric"]
        validation_value = _validation_value(metrics, main_metric)
    # Any error fails this experiment only, so every exception is caught; an interrupt still stops the batch.
    except Exception as caught:  # noqa: BLE001
        write_traceback(record, traceback.format_exc())
        error = _first_line(caught)
        log_line(record, f"The experiment failed: {error}")
    return {
        "settings_file": settings_file.name,
        "status": "finished" if error is None else "failed",
        "main_metric": main_metric,
        "validation_value": validation_value,
        "run_time_seconds": round(time.perf_counter() - started, 1),
        "error": error,
    }


def _validation_value(metrics: pd.DataFrame, main_metric: str) -> float:
    """The main metric on all the validation rows before calibration, from an experiment's metrics table.

    The calibration is fitted on the validation rows, so the metric before
    it is the one experiments with and without calibration compare by.
    """
    is_main = (
        (metrics["row_set"] == "validation")
        & (metrics["segment"] == ALL_ROWS)
        & (metrics["calibration"] == BEFORE_CALIBRATION)
        & (metrics["metric"] == main_metric)
    )
    return metrics.loc[is_main, "value"].item()


def _first_line(error: Exception) -> str:
    """The first line of an error, after the name of its type, as in ``"ValueError: Missing experiment setting 'seed'."``."""
    return f"{type(error).__name__}: {error}".splitlines()[0]
