"""The evaluation part of an experiment's record: the metrics table, the key metrics table, the evaluation tables and
plots, LightGBM's built-in importance, and the evaluation's log lines, each output failing alone.

The evaluation module works out the metrics and the evaluation tables and
writes nothing; this module writes them, the plots and the log lines into
the record, and keeps the list of the outputs that failed.

The functions that can make one output fail alone are called through the
module that does the work, so that a test makes that output fail by
replacing the function in that module: the metrics table, the key metrics
table and each evaluation table (as in ``evaluation.lift_table``), each plot (as in
``plots.roc_plot``), LightGBM's built-in importance table
(``lightgbm_model.lightgbm_importance_table``) and the writing of the
metrics table (``record.write_metrics``). The functions that round a
table and write a table's or a plot's file, the failed outputs and the
log lines (``rounded``, ``write_table``, ``write_plot``,
``write_failed_outputs`` and ``log_line``) are imported by name: no test
makes them fail.
"""

from pathlib import Path

import pandas as pd

from . import evaluation, lightgbm_model, plots, record
from .algorithms import predict
from .evaluation import main_metric_value, try_output
from .record import (
    CALIBRATION_PLOT_FILE,
    CALIBRATION_TABLE_FILE,
    CLASS_PREDICTIONS_PLOT_FILE,
    CONFUSION_MATRIX_FILE,
    CUMULATIVE_GAINS_PLOT_FILE,
    FAILED_OUTPUTS_FILE,
    IMPORTANCE_FILE,
    IMPORTANCE_PLOT_FILE,
    LIFT_FILE,
    LIFT_PLOT_FILE,
    LIGHTGBM_IMPORTANCE_FILE,
    LIGHTGBM_IMPORTANCE_PLOT_FILE,
    METRICS_FILE,
    METRICS_KEY_FILE,
    PRECISION_RECALL_PLOT_FILE,
    ROC_PLOT_FILE,
    TOP_SHARES_FILE,
    first_line,
    log_line,
    rounded,
    write_failed_outputs,
    write_plot,
    write_table,
)
from .treatment import apply_treatment

# The columns of the lift table the log ends with, of the test rows: the decile, its rows, positive-class rows, target
# rate and lift, the lift interval, then the cumulative share of the rows, the capture rate and the cumulative lift.
LOGGED_LIFT_COLUMNS = [
    "decile",
    "n",
    "n_positive",
    "target_rate",
    "lift",
    "lift_low",
    "lift_high",
    "cumulative_share",
    "capture_rate",
    "cumulative_lift",
]


def write_evaluation(
    folder: Path,
    settings: dict,
    df: pd.DataFrame,
    row_sets: pd.Series,
    y: pd.Series,
    predictions: pd.Series,
    model,
    fitted_model,
    learned_steps: list[dict],
) -> pd.DataFrame | None:
    """Write the evaluation part of an experiment's record into ``folder`` and its log, and return the metrics table,
    or None when the metrics table failed.

    ``settings`` are the experiment's resolved settings; ``df`` its rows,
    as the table holds them, before the treatment steps; ``row_sets``,
    ``y`` and ``predictions`` each row's row set, 0/1 target and
    prediction; ``model`` the experiment's model, which gave the
    predictions; ``fitted_model`` the model as it was fitted, the base
    model, which is ``model`` itself when ``calibrate`` is off; and
    ``learned_steps`` the learned treatment steps. With ``calibrate`` on,
    the model is the calibrated model, so every metric, table and plot is
    of it. In order:

    1. the metrics table (``metrics_table``), for each row set, and for
       each level of each column the ``segments`` setting names, with
       precision, recall, F1 and accuracy at each of the ``thresholds``,
       and the lift and capture rate at each of the ``top_shares``;
       written as ``metrics.csv``;
    2. the key metrics table (``key_metrics_table``) of the metrics table,
       with the ``top_shares``, written as ``metrics_key.csv``;
    3. the lift, top shares, confusion matrix, calibration and importance
       tables (``lift_by_decile.csv``, ``top_shares.csv``,
       ``confusion_matrix.csv``, ``calibration_by_decile.csv``,
       ``importance.csv``);
    4. the plots of the predictions, ``roc.png``, ``precision_recall.png``
       and ``class_predictions.png``, then those of the tables,
       ``calibration_by_decile.png``, ``lift_by_decile.png``,
       ``cumulative_gains.png`` and ``importance.png``, drawn with no display;
    5. for LightGBM, its built-in importance, ``lightgbm_importance.csv``
       and ``lightgbm_importance.png``, of ``fitted_model``;
    6. the log's lift table of the test rows, then its main metric line,
       then a line for each output that failed and their count.

    ``metrics.csv``, ``metrics_key.csv`` and the lift, top shares,
    confusion matrix and calibration tables are rounded to 3 decimals as
    they are written (``record.rounded``); the importance tables are not,
    and the metrics table returned and the main metric line keep full
    precision.

    Each metric, table and plot is worked out through ``try_output``, so one
    that raises stops nothing else: a metric that fails is missing for the
    rows it failed on, a table or plot that fails is not written, nor a plot
    drawn from a table that failed. The metrics table as a whole is one
    output too, named ``metrics.csv``: when it raises outside a single
    metric, or as it is written, it is not written, the main metric's line
    gives it as missing, and None is returned. The key metrics table is one
    output, named ``metrics_key.csv``: it is not written when the metrics
    table failed, nor when it raises itself. The tracebacks of the outputs
    that failed are written as ``failed_outputs.txt``. An interrupt still
    stops the experiment.
    """
    failures = []
    metrics = try_output(
        METRICS_FILE,
        lambda: _write_metrics_table(folder, settings, df, row_sets, y, predictions, failures),
        failures,
    )
    if metrics is not None:
        try_output(METRICS_KEY_FILE, lambda: _write_key_metrics(folder, metrics, settings["top_shares"]), failures)
    test_features = df.loc[row_sets == "test", settings["features"]]
    tables = _evaluation_tables(settings, row_sets, y, predictions, model, learned_steps, test_features, failures)
    _write_tables(folder, tables)
    _write_prediction_plots(folder, row_sets, y, predictions, failures)
    _write_table_plots(folder, tables, failures)
    if settings["algorithm"] == "lightgbm":
        _write_lightgbm_importance(folder, fitted_model, test_features, learned_steps, settings["seed"], failures)
    if tables[LIFT_FILE] is not None:
        _log_test_lift(folder, tables[LIFT_FILE])
    log_line(folder, _main_metric_line(metrics, settings["main_metric"]))
    _log_failures(folder, failures)
    return metrics


def _write_metrics_table(
    folder: Path,
    settings: dict,
    df: pd.DataFrame,
    row_sets: pd.Series,
    y: pd.Series,
    predictions: pd.Series,
    failures: list[dict],
) -> pd.DataFrame:
    """Work out the metrics table, with the thresholds, the top shares, the segments and the fewest rows of a segment's
    level the settings give, write it as ``metrics.csv`` and return it.

    A metric that raises is missing, and added to ``failures``.
    """
    metrics = evaluation.metrics_table(
        row_sets,
        y,
        predictions,
        settings["thresholds"],
        settings["top_shares"],
        df[settings["segments"]],
        settings["min_segment_rows"],
        failures,
    )
    record.write_metrics(folder, metrics)
    return metrics


def _write_key_metrics(folder: Path, metrics: pd.DataFrame, top_shares: list[float]) -> None:
    """Work out the key metrics table from the metrics table, with the top shares the settings give, and write it as
    ``metrics_key.csv``, rounded to 3 decimals (``rounded``)."""
    write_table(folder, METRICS_KEY_FILE, rounded(evaluation.key_metrics_table(metrics, top_shares)))


def _evaluation_tables(
    settings: dict,
    row_sets: pd.Series,
    y: pd.Series,
    predictions: pd.Series,
    model,
    learned_steps: list[dict],
    test_features: pd.DataFrame,
    failures: list[dict],
) -> dict[str, pd.DataFrame | None]:
    """Work out the lift, top shares, confusion matrix, calibration and importance tables, and return each by its file
    name, or None for one that failed.

    The importance shuffles each feature of ``test_features``, the test
    rows as the table holds them, before the treatment steps, so a feature
    is shuffled whole however many columns its treatment makes; the
    shuffled rows are treated and scored by ``model`` as every row is, the
    calibrated model when the model is calibrated.

    Each table is worked out through ``try_output``, named by its file: one
    that raises is None and is added to ``failures``.
    """
    thresholds, top_shares = settings["thresholds"], settings["top_shares"]

    def score_rows(rows: pd.DataFrame):
        return predict(settings["algorithm"], model, apply_treatment(rows, learned_steps))

    return {
        LIFT_FILE: try_output(LIFT_FILE, lambda: evaluation.lift_table(row_sets, y, predictions), failures),
        TOP_SHARES_FILE: try_output(
            TOP_SHARES_FILE, lambda: evaluation.top_shares_table(row_sets, y, predictions, top_shares), failures
        ),
        CONFUSION_MATRIX_FILE: try_output(
            CONFUSION_MATRIX_FILE,
            lambda: evaluation.confusion_matrix_table(row_sets, y, predictions, thresholds, top_shares),
            failures,
        ),
        CALIBRATION_TABLE_FILE: try_output(
            CALIBRATION_TABLE_FILE, lambda: evaluation.calibration_table(row_sets, y, predictions), failures
        ),
        IMPORTANCE_FILE: try_output(
            IMPORTANCE_FILE,
            lambda: evaluation.importance_table(score_rows, test_features, y, settings["seed"]),
            failures,
        ),
    }


def _write_tables(folder: Path, tables: dict[str, pd.DataFrame | None]) -> None:
    """Write each table of ``tables`` into the record under its file name, leaving out a table that is None.

    The lift, top shares, confusion matrix and calibration tables are
    written rounded to 3 decimals (``rounded``); the importance table as it
    is, as small falls in the AUC matter.
    """
    for file_name in [LIFT_FILE, TOP_SHARES_FILE, CONFUSION_MATRIX_FILE, CALIBRATION_TABLE_FILE]:
        if tables[file_name] is not None:
            write_table(folder, file_name, rounded(tables[file_name]))
    if tables[IMPORTANCE_FILE] is not None:
        write_table(folder, IMPORTANCE_FILE, tables[IMPORTANCE_FILE])


def _write_prediction_plots(
    folder: Path, row_sets: pd.Series, y: pd.Series, predictions: pd.Series, failures: list[dict]
) -> None:
    """Draw the plots of the predictions, the ROC, precision-recall and class predictions plots, and write them into
    the record.

    Each plot is drawn and written inside ``try_output``, so a plot that
    fails as it is written as a PNG fails alone too: it is not written and
    is added to ``failures``.
    """
    try_output(
        ROC_PLOT_FILE, lambda: write_plot(folder, ROC_PLOT_FILE, plots.roc_plot(row_sets, y, predictions)), failures
    )
    try_output(
        PRECISION_RECALL_PLOT_FILE,
        lambda: write_plot(folder, PRECISION_RECALL_PLOT_FILE, plots.precision_recall_plot(row_sets, y, predictions)),
        failures,
    )
    try_output(
        CLASS_PREDICTIONS_PLOT_FILE,
        lambda: write_plot(folder, CLASS_PREDICTIONS_PLOT_FILE, plots.class_predictions_plot(row_sets, y, predictions)),
        failures,
    )


def _write_table_plots(folder: Path, tables: dict[str, pd.DataFrame | None], failures: list[dict]) -> None:
    """Draw the plots of the evaluation tables, the calibration, lift, cumulative gains and importance plots, and
    write them into the record.

    ``tables`` is what ``_evaluation_tables`` returns. A plot of a table
    that failed (None) is not drawn. Each other plot is drawn and written
    inside ``try_output``: one that raises is not written and is added to
    ``failures``.
    """
    calibration, lift, importance = tables[CALIBRATION_TABLE_FILE], tables[LIFT_FILE], tables[IMPORTANCE_FILE]
    if calibration is not None:
        try_output(
            CALIBRATION_PLOT_FILE,
            lambda: write_plot(folder, CALIBRATION_PLOT_FILE, plots.calibration_plot(calibration)),
            failures,
        )
    if lift is not None:
        try_output(LIFT_PLOT_FILE, lambda: write_plot(folder, LIFT_PLOT_FILE, plots.lift_plot(lift)), failures)
        try_output(
            CUMULATIVE_GAINS_PLOT_FILE,
            lambda: write_plot(folder, CUMULATIVE_GAINS_PLOT_FILE, plots.cumulative_gains_plot(lift)),
            failures,
        )
    if importance is not None:
        try_output(
            IMPORTANCE_PLOT_FILE,
            lambda: write_plot(folder, IMPORTANCE_PLOT_FILE, plots.importance_plot(importance)),
            failures,
        )


def _write_lightgbm_importance(
    folder: Path,
    model,
    test_features: pd.DataFrame,
    learned_steps: list[dict],
    seed: int,
    failures: list[dict],
) -> None:
    """Write LightGBM's built-in importance table and its plot into the record, of the test rows treated as the model's.

    ``model`` is the fitted LightGBM model, the base model when the
    experiment's model is calibrated. Each is worked out through
    ``try_output``: one that raises is not written and is added to
    ``failures``, and the plot is not drawn when the table failed.
    """
    importance = try_output(
        LIGHTGBM_IMPORTANCE_FILE,
        lambda: lightgbm_model.lightgbm_importance_table(model, apply_treatment(test_features, learned_steps), seed),
        failures,
    )
    if importance is not None:
        write_table(folder, LIGHTGBM_IMPORTANCE_FILE, importance)
        try_output(
            LIGHTGBM_IMPORTANCE_PLOT_FILE,
            lambda: write_plot(folder, LIGHTGBM_IMPORTANCE_PLOT_FILE, plots.lightgbm_importance_plot(importance)),
            failures,
        )


def _log_test_lift(folder: Path, lift: pd.DataFrame) -> None:
    """Log the lift table of the test rows: a line that names it, then a line per decile, with the columns of
    ``LOGGED_LIFT_COLUMNS`` and every rate, lift and share to three decimals.

    The values are those of ``lift_by_decile.csv``.
    """
    log_line(folder, "The lift table of the test rows:")
    test = lift.loc[lift["row_set"] == "test", LOGGED_LIFT_COLUMNS]
    for line in test.to_string(index=False, float_format="{:.3f}".format, na_rep="missing").splitlines():
        log_line(folder, line)


def _main_metric_line(metrics: pd.DataFrame | None, main_metric: str) -> str:
    """The log line that gives the main metric on all the test rows, then on all the validation rows.

    The test rows judge a model; the validation rows beside them show
    overfitting. With ``calibrate`` on, the calibration is fitted on the
    validation rows, so the metric there is a little flattered; the test
    rows are still never used. A value that is missing, such as one that
    failed, or both when the metrics table failed (``metrics`` None), is
    given as ``missing``.
    """
    test, validation = (
        _metric_text(main_metric_value(metrics, main_metric, row_set)) for row_set in ["test", "validation"]
    )
    return f"{main_metric} on the test rows: {test}, on the validation rows: {validation} (the main metric)."


def _metric_text(value: float) -> str:
    """A metric's value to four decimals for the log, or ``missing``."""
    return "missing" if pd.isna(value) else f"{value:.4f}"


def _log_failures(folder: Path, failures: list[dict]) -> None:
    """Log each output of the evaluation that failed, then how many failed, and write their tracebacks into the record.

    ``failures`` is the list ``try_output`` filled. Each output that failed
    gets one line, with the first line of its error; a metric that failed
    on several groups of rows (row sets and segments' levels) gets one
    line that counts them, with the first one's error. The last line
    counts the outputs that failed, and the full tracebacks go into
    ``failed_outputs.txt``. With no failure, nothing is logged or written.
    """
    if not failures:
        return
    by_name = {}
    for failure in failures:
        by_name.setdefault(failure["name"], []).append(failure)
    for name, failed in by_name.items():
        groups = f" on {len(failed)} groups of rows" if len(failed) > 1 else ""
        log_line(folder, f"Failed and left out: {name}{groups}: {first_line(failed[0]['error'])}")
    write_failed_outputs(folder, failures)
    log_line(
        folder,
        f"Outputs of the evaluation that failed and were left out: {len(by_name)}. "
        f"Their tracebacks are in {FAILED_OUTPUTS_FILE}.",
    )
