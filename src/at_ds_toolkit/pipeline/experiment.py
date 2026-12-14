"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

from pathlib import Path

import pandas as pd

from .algorithms import fit_model, predict
from .checks import check_row_sets, check_table
from .evaluation import metrics_table
from .record import log_line, start_record, write_metrics, write_model, write_treatment
from .row_sets import ROW_SETS, assign_row_sets
from .settings import WOE_ALGORITHMS, check_experiment_settings
from .treatment import apply_treatment, learn_treatment


def run_experiment(settings: dict, df: pd.DataFrame, record_folder: str | Path) -> pd.DataFrame:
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
    3. the treatment steps learn their values from the training rows only
       (the ``woe`` step from their target too), with their own settings
       under ``treatment_settings``, and are applied to every row;
    4. the algorithm is fitted on the training rows, with the
       hyperparameters handed over unchanged plus the seed (the WoE model
       and the IV model take none, and the log says so when some are given);
    5. every row is scored, and the metrics table (``metrics_table``) is
       worked out for each row set.

    The record folder then holds ``settings.yaml``, ``treatment.json``,
    the model (``model.pkl``, or for the WoE model and the IV model their
    readable tables, ``model.json``), ``metrics.csv`` and ``log.txt``, whose lines are printed
    as they are written. Each check before fitting raises a ValueError
    with one line that names the column or the row set at fault.
    """
    check_experiment_settings(settings)
    target, features, algorithm = settings["target"], settings["features"], settings["algorithm"]
    check_table(df, settings)
    folder = start_record(record_folder, settings)
    y = df[target].astype("int64")

    row_sets = assign_row_sets(df, settings["split"], settings["key"])
    log_line(folder, _row_sets_line(row_sets, y, settings["split"].get("by", settings["key"])))
    check_row_sets(df, settings, row_sets)
    training = row_sets == "training"

    treatment_settings = settings.get("treatment_settings", {})
    learned_steps = learn_treatment(df.loc[training, features], settings["treatment"], y[training], treatment_settings)
    write_treatment(folder, learned_steps)
    x = apply_treatment(df[features], learned_steps)
    steps = ", ".join(settings["treatment"]) or "none"
    log_line(folder, f"Treatment steps learned from the training rows: {steps}.")

    hyperparameters = settings["hyperparameters"]
    model = fit_model(algorithm, x[training], y[training], hyperparameters, settings["seed"], learned_steps)
    write_model(folder, model)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")
    if algorithm in WOE_ALGORITHMS and hyperparameters:
        unused = ", ".join(hyperparameters)
        log_line(folder, f"The {algorithm} model takes no hyperparameters: {unused} not used.")

    predictions = pd.Series(predict(algorithm, model, x), index=df.index)
    metrics = metrics_table(row_sets, y, predictions)
    write_metrics(folder, metrics)
    log_line(folder, _main_metric_line(metrics, settings["main_metric"]))
    return metrics


def _row_sets_line(row_sets: pd.Series, y: pd.Series, by: str) -> str:
    """The log line that gives each row set's row count and target rate, and the column the split hashed."""
    parts = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        rate = y[in_set].mean() if in_set.any() else float("nan")
        parts.append(f"{in_set.sum():,} {row_set} rows (target rate {rate:.3f})")
    return f"Row sets by the hash of {by!r}: {', '.join(parts)}."


def _main_metric_line(metrics: pd.DataFrame, main_metric: str) -> str:
    """The log line that gives the main metric on the validation rows."""
    is_main = (metrics["row_set"] == "validation") & (metrics["metric"] == main_metric)
    return f"{main_metric} on the validation rows: {metrics.loc[is_main, 'value'].item():.4f} (the main metric)."
