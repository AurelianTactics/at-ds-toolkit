"""The experiment batch: every experiment settings file of a folder run one after another, a failure stopping none."""

import re
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .evaluation import main_metric_value
from .experiment import run_experiment
from .record import (
    FINISHED_STATUS,
    SETTINGS_HASH_NAME,
    first_line,
    log_line,
    make_new_or_empty_folder,
    run_name_stem,
    write_traceback,
)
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
    in name order, each resolved with ``resolve_experiment_settings`` (laid
    over its base file, checked and given every default) and run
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
    - ``test_value``: the main metric on all the test rows, before any calibration, missing when failed
    - ``validation_value``: the same on all the validation rows, beside it so that overfitting shows
    - ``run_time_seconds``: the seconds the experiment took, to a tenth of a second
    - ``error``: the first line of the error, missing when finished

    Before any experiment, a ValueError stops the batch when there is no
    settings file or folder at ``path``, when the folder holds no ``.yaml``
    file, or when ``records_folder`` already holds files: each batch writes
    into a new or empty folder, so no record mixes with an earlier one.
    """
    records_folder = Path(records_folder)
    settings_files = find_settings_files(Path(path))
    make_new_or_empty_folder(
        records_folder, f"Records folder {records_folder} already holds files: give each batch a new one."
    )
    rows = []
    for number, settings_file in enumerate(settings_files, start=1):
        print(f"Experiment {number} of {len(settings_files)}: {settings_file.name}")
        rows.append(_run_one(settings_file, df, records_folder / settings_file.stem, git_commit, tuner))
    table = pd.DataFrame(rows)
    table.to_csv(records_folder / BATCH_FILE, index=False)
    print(table.to_string(index=False))
    return table


def find_settings_files(path: Path) -> list[Path]:
    """Return the experiment settings files at ``path``: the file itself, or every ``.yaml`` file of the folder, in name order.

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
    main_metric, test_value, validation_value, error = None, float("nan"), float("nan"), None
    try:
        settings = resolve_experiment_settings(settings_file)
        metrics = run_experiment(settings, df, record, git_commit, tuner)
        main_metric = settings["main_metric"]
        test_value, validation_value = main_metric_values(metrics, main_metric)
    # Any error fails this experiment only, so every exception is caught; an interrupt still stops the batch.
    except Exception as caught:  # noqa: BLE001
        write_traceback(record, traceback.format_exc())
        error = first_line(caught)
        log_line(record, f"The experiment failed: {error}")
    status = "finished" if error is None else "failed"
    run_time_seconds = round(time.perf_counter() - started, 1)
    return closing_row(settings_file, status, main_metric, test_value, validation_value, run_time_seconds, error)


def main_metric_values(metrics: pd.DataFrame | None, main_metric: str) -> tuple[float, float]:
    """Return the main metric on all the test rows and on all the validation rows, before any calibration, as a closing
    row gives them.

    ``metrics`` is an experiment's metrics table, or None when its metrics
    table failed: both values are then missing.
    """
    return main_metric_value(metrics, main_metric, "test"), main_metric_value(metrics, main_metric, "validation")


def closing_row(
    settings_file: str | Path,
    status: str,
    main_metric: str | None = None,
    test_value: float = float("nan"),
    validation_value: float = float("nan"),
    run_time_seconds: float = 0.0,
    error: str | None = None,
) -> dict:
    """Return one settings file's row of a batch's closing table, its columns in the table's order.

    ``settings_file`` is the settings file's path, of which the row keeps
    the name. The columns are those ``run_batch`` lists; a batch run as a
    job adds ``run_name`` after them.
    """
    return {
        "settings_file": Path(settings_file).name,
        "status": status,
        "main_metric": main_metric,
        "test_value": test_value,
        "validation_value": validation_value,
        "run_time_seconds": run_time_seconds,
        "error": error,
    }


def finished_run(
    statuses: pd.DataFrame, settings: pd.DataFrame, settings_path: str | Path, resolved_hash: str
) -> str | None:
    """Return the name of the latest finished run of a settings file with the same hash of resolved settings, or None.

    This is the decision ``skip_finished`` makes for each settings file of a
    batch run as a job: a settings file with such a run is skipped, and one
    without is run. It is kept with the batch, though only the job entry
    calls it, because it decides which settings files of a batch run; it
    reads runs the Snowflake module has already read, and imports no
    Snowflake. ``resolved_hash`` is the hash of the settings file's
    resolved settings (``settings_hash``). ``statuses`` and ``settings`` are the runs of the
    project's Snowflake experiment as the Snowflake module reads them:
    each run's ``run_name`` and ``status`` (``read_run_statuses``), and each
    run's ``run_name`` and logged settings, ``settings_hash`` among them
    (``read_run_settings``). A run whose settings were not read back, or
    that logged no hash, never skips.

    A run is of the settings file when its name is the file's
    ``run_name_stem`` then a start time, as in ``DROP_INCOME_20261215_150427``
    for ``experiments/drop_income.yaml``; a run of ``drop_income_v2.yaml``
    is not. It counts only when its status is ``FINISHED`` and its
    ``settings_hash`` is ``resolved_hash``, so a settings file whose resolved
    settings changed, or whose only runs failed, is run again. Of several,
    the latest is named, by the start time in its name.
    """
    if SETTINGS_HASH_NAME not in settings.columns:
        return None
    runs = statuses.merge(settings[["run_name", SETTINGS_HASH_NAME]], on="run_name", how="left")
    of_file = runs["run_name"].str.fullmatch(re.escape(run_name_stem(settings_path)) + r"_\d{8}_\d{6}")
    finished = runs[of_file & (runs["status"] == FINISHED_STATUS) & (runs[SETTINGS_HASH_NAME] == resolved_hash)]
    if finished.empty:
        return None
    return max(finished["run_name"])
