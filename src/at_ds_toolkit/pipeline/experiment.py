"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

from pathlib import Path

import pandas as pd

from . import lightgbm_model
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
       hyperparameters handed over unchanged plus the seed, and for
       LightGBM the monotonic directions and early stopping on the
       validation rows (the WoE model and the IV model take no
       hyperparameters, and the log says so when some are given);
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

    validation = row_sets == "validation"
    model = fit_model(
        algorithm,
        x[training],
        y[training],
        settings["hyperparameters"],
        settings["seed"],
        settings.get("monotonic"),
        settings.get("early_stopping_rounds"),
        x[validation],
        y[validation],
        learned_steps,
    )
    write_model(folder, model)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")
    for line in _fit_lines(settings, model):
        log_line(folder, line)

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


def _fit_lines(settings: dict, model) -> list[str]:
    """The log lines on what the fit used and did not: hyperparameters, monotonic directions and early stopping.

    The WoE model and the IV model take no hyperparameters, so any given
    them get a line saying they were not used. Only LightGBM uses the
    ``monotonic`` and ``early_stopping_rounds`` settings, and early stopping
    only for gradient boosting, so a setting given to another algorithm, or
    early stopping given to a random forest, gets a line saying it was not
    used.
    """
    algorithm, rounds = settings["algorithm"], settings.get("early_stopping_rounds")
    lines = []
    if algorithm in WOE_ALGORITHMS and settings["hyperparameters"]:
        unused = ", ".join(settings["hyperparameters"])
        lines.append(f"The {algorithm} model takes no hyperparameters: {unused} not used.")
    if "monotonic" in settings:
        if algorithm == "lightgbm":
            directions = ", ".join(f"{name} {direction}" for name, direction in settings["monotonic"].items())
            lines.append(f"Monotonic directions enforced by LightGBM: {directions or 'none'}.")
        else:
            lines.append(
                f"The setting 'monotonic' was not used: only lightgbm takes monotonic directions, not {algorithm}."
            )
    if rounds is not None:
        boosting_type = settings["hyperparameters"].get("boosting_type", "gbdt")
        if algorithm != "lightgbm":
            lines.append(
                f"The setting 'early_stopping_rounds' was not used: only lightgbm stops early, not {algorithm}."
            )
        elif not lightgbm_model.uses_early_stopping(settings["hyperparameters"]):
            lines.append(
                "The setting 'early_stopping_rounds' was not used: early stopping is for gradient boosting "
                f"(boosting_type gbdt), not boosting_type {boosting_type!r}; every tree was fitted."
            )
        else:
            lines.append(lightgbm_model.early_stopping_line(model, rounds))
    return lines


def _main_metric_line(metrics: pd.DataFrame, main_metric: str) -> str:
    """The log line that gives the main metric on the validation rows."""
    is_main = (metrics["row_set"] == "validation") & (metrics["metric"] == main_metric)
    return f"{main_metric} on the validation rows: {metrics.loc[is_main, 'value'].item():.4f} (the main metric)."
