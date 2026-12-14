"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

import platform
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .algorithms import fit_model, predict
from .checks import check_row_sets, check_table
from .evaluation import metrics_table
from .record import (
    log_line,
    package_versions,
    start_record,
    write_metrics,
    write_model,
    write_run_facts,
    write_treatment,
)
from .row_sets import ROW_SETS, assign_row_sets
from .settings import check_experiment_settings
from .treatment import apply_treatment, learn_treatment

# What the run facts give as the git commit when none was passed in.
NO_GIT_COMMIT = "(none passed)"


def run_experiment(
    settings: dict, df: pd.DataFrame, record_folder: str | Path, git_commit: str | None = None
) -> pd.DataFrame:
    """Run one experiment on the rows of ``df``, write its record into ``record_folder``, and return its metrics table.

    ``settings`` is the experiment's resolved settings, checked first by
    ``check_experiment_settings``, and the table next by ``check_table``
    (the target, the key, the listed features); a fault stops the
    experiment before any file is written. Then, in order:

    1. the record folder is made and the settings written into it;
    2. each row is assigned to the training, validation or test rows
       (``assign_row_sets``), and ``check_row_sets`` stops the experiment
       on a row set that is empty or holds a single class, or a feature
       that is a constant column in the training rows;
    3. the treatment steps learn their values from the training rows'
       features only, and are applied to every row;
    4. the algorithm is fitted on the training rows, with the
       hyperparameters handed over unchanged plus the seed;
    5. every row is scored, and the metrics table (``metrics_table``) is
       worked out for each row set.

    The record folder then holds ``settings.yaml``, ``treatment.json``,
    ``model.pkl``, ``metrics.csv``, ``log.txt``, whose lines are printed as
    they are written, and ``run_facts.yaml``: what is needed to repeat the
    experiment (both seeds, the git commit, the versions of Python and of the
    pinned runtime packages, the table and its row count, the features the
    model was fitted on, each row set's row count and target rate, and the
    start time, end time and run time). ``git_commit`` is passed in, because
    a job has no git repository; when it is None, the run facts say so. Each
    check before fitting raises a ValueError with one line that names the
    column or the row set at fault.
    """
    started = datetime.now(UTC)
    check_experiment_settings(settings)
    target, features, algorithm = settings["target"], settings["features"], settings["algorithm"]
    check_table(df, settings)
    folder = start_record(record_folder, settings)
    y = df[target].astype("int64")

    row_sets = assign_row_sets(df, settings["split"], settings["key"])
    log_line(folder, _row_sets_line(row_sets, y, settings["split"].get("by", settings["key"])))
    check_row_sets(df, settings, row_sets)
    training = row_sets == "training"

    learned_steps = learn_treatment(df.loc[training, features], settings["treatment"])
    write_treatment(folder, learned_steps)
    x = apply_treatment(df[features], learned_steps)
    steps = ", ".join(settings["treatment"]) or "none"
    log_line(folder, f"Treatment steps learned from the training rows: {steps}.")

    model = fit_model(algorithm, x[training], y[training], settings["hyperparameters"], settings["seed"])
    write_model(folder, model)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")

    predictions = pd.Series(predict(algorithm, model, x), index=df.index)
    metrics = metrics_table(row_sets, y, predictions)
    write_metrics(folder, metrics)
    log_line(folder, _main_metric_line(metrics, settings["main_metric"]))
    write_run_facts(folder, _run_facts(settings, git_commit, len(df), list(x.columns), row_sets, y, started))
    return metrics


def _row_sets_line(row_sets: pd.Series, y: pd.Series, by: str) -> str:
    """The log line that gives each row set's row count and target rate, and the column the split hashed."""
    parts = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        rate = y[in_set].mean() if in_set.any() else float("nan")
        parts.append(f"{in_set.sum():,} {row_set} rows (target rate {rate:.3f})")
    return f"Row sets by the hash of {by!r}: {', '.join(parts)}."


def _run_facts(
    settings: dict,
    git_commit: str | None,
    table_rows: int,
    fitted_features: list[str],
    row_sets: pd.Series,
    y: pd.Series,
    started: datetime,
) -> dict:
    """The run facts of the record: what is needed to repeat the experiment and to know what it ran on.

    The experiment ends now: its end time is taken here, and its run time is
    the seconds from ``started``. Both times are UTC, to the second.
    """
    ended = datetime.now(UTC)
    return {
        "seed": settings["seed"],
        "split_seed": settings["split"]["seed"],
        "git_commit": NO_GIT_COMMIT if git_commit is None else git_commit,
        "python": platform.python_version(),
        "packages": package_versions(),
        "table": settings["table"],
        "table_rows": table_rows,
        "features": fitted_features,
        "row_sets": {
            row_set: {"rows": int((row_sets == row_set).sum()), "target_rate": float(y[row_sets == row_set].mean())}
            for row_set in ROW_SETS
        },
        "started": started.isoformat(timespec="seconds"),
        "ended": ended.isoformat(timespec="seconds"),
        "run_time_seconds": round((ended - started).total_seconds(), 1),
    }


def _main_metric_line(metrics: pd.DataFrame, main_metric: str) -> str:
    """The log line that gives the main metric on the validation rows."""
    is_main = (metrics["row_set"] == "validation") & (metrics["metric"] == main_metric)
    return f"{main_metric} on the validation rows: {metrics.loc[is_main, 'value'].item():.4f} (the main metric)."
