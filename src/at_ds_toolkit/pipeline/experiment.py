"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

from pathlib import Path

import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist, _check_target
from . import logistic_model
from .algorithms import check_features, fit_model, predict
from .evaluation import metrics_table
from .record import log_line, start_record, write_coefficients, write_metrics, write_model, write_treatment
from .row_sets import ROW_SETS, assign_row_sets
from .settings import check_experiment_settings
from .treatment import apply_treatment, learn_treatment


def run_experiment(settings: dict, df: pd.DataFrame, record_folder: str | Path) -> pd.DataFrame:
    """Run one experiment on the rows of ``df``, write its record into ``record_folder``, and return its metrics table.

    ``settings`` is the experiment's resolved settings, checked first by
    ``check_experiment_settings``; a fault stops the experiment before any
    file is written. Then, in order:

    1. the record folder is made and the settings written into it;
    2. each row is assigned to the training, validation or test rows
       (``assign_row_sets``);
    3. the treatment steps learn their values from the training rows'
       features only, in the order the settings list them, each with its
       own settings from ``treatment_settings``, and are applied to every
       row;
    4. the algorithm is fitted on the training rows, with the
       hyperparameters handed over unchanged plus the seed, once it is
       checked that it can use the treated features;
    5. every row is scored, and the metrics table (``metrics_table``) is
       worked out for each row set.

    The record folder then holds ``settings.yaml``, ``treatment.json``,
    ``model.pkl``, ``metrics.csv`` and ``log.txt``, whose lines are printed
    as they are written, and for logistic regression ``coefficients.csv``
    too. A target that is not 0/1, a target, key or feature that is not in
    ``df``, or treated features the algorithm cannot use, such as a
    missing value left for logistic regression, raises a ValueError.
    """
    check_experiment_settings(settings)
    target, features, algorithm = settings["target"], settings["features"], settings["algorithm"]
    _check_target(df, target)
    _check_columns_exist(df, features)
    folder = start_record(record_folder, settings)
    y = df[target].astype("int64")

    row_sets = assign_row_sets(df, settings["split"], settings["key"])
    log_line(folder, _row_sets_line(row_sets, y, settings["split"].get("by", settings["key"])))
    training = row_sets == "training"

    treatment_settings = settings.get("treatment_settings", {})
    learned_steps = learn_treatment(df.loc[training, features], settings["treatment"], treatment_settings)
    write_treatment(folder, learned_steps)
    x = apply_treatment(df[features], learned_steps)
    steps = ", ".join(settings["treatment"]) or "none"
    log_line(folder, f"Treatment steps learned from the training rows: {steps}.")
    check_features(algorithm, x)

    model = fit_model(algorithm, x[training], y[training], settings["hyperparameters"], settings["seed"])
    write_model(folder, model)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")
    if algorithm == "logistic":
        write_coefficients(folder, logistic_model.coefficients(model))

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
