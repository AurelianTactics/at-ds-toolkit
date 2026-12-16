"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist
from . import lightgbm_model, logistic_model, plots, scorecard_model
from .algorithms import check_features, fit_model, predict
from .calibration import apply_calibration, fit_calibration
from .checks import check_row_sets, check_table
from .evaluation import (
    DEFAULT_TOP_SHARES,
    HIGHER_IS_BETTER,
    MIN_SEGMENT_ROWS,
    _metric,
    calibration_table,
    confusion_matrix_table,
    importance_table,
    lift_table,
    main_metric_value,
    metrics_table,
    top_shares_table,
    try_output,
)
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
    PRECISION_RECALL_PLOT_FILE,
    ROC_PLOT_FILE,
    TOP_SHARES_FILE,
    first_line,
    log_line,
    package_versions,
    start_record,
    write_calibration,
    write_coefficients,
    write_failed_outputs,
    write_metrics,
    write_model,
    write_plot,
    write_points,
    write_run_facts,
    write_table,
    write_treatment,
    write_trials,
)
from .row_sets import ROW_SETS, assign_row_sets
from .settings import DEFAULT_CALIBRATION_METHOD, NOTHING_TO_TUNE, check_experiment_settings
from .treatment import apply_treatment, learn_treatment
from .tuning import random_search

# What the run facts give as the git commit when none was passed in.
NO_GIT_COMMIT = "(none passed)"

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


def run_experiment(
    settings: dict,
    df: pd.DataFrame,
    record_folder: str | Path,
    git_commit: str | None = None,
    tuner: Callable = random_search,
) -> pd.DataFrame | None:
    """Run one experiment on the rows of ``df``, write its record into ``record_folder``, and return its metrics table,
    or None when the metrics table failed.

    ``settings`` is the experiment's resolved settings, checked first by
    ``check_experiment_settings``, and the table next by ``check_table``
    (the target, the key, the listed features); a fault stops the
    experiment before any file is written. Then, in order:

    1. the record folder is made and the settings written into it;
    2. each row is assigned to the training, validation or test rows
       (``assign_row_sets``); with a split by dates, the rows in no date
       range and the rows with a missing date are left out, and counted in
       the log. Then ``check_row_sets`` stops the experiment on a row set
       that is empty or holds a single class, or a feature that is a
       constant column in the training rows;
    3. the treatment steps learn their values from the training rows only
       (the ``woe`` step from their target too), with their own settings
       under ``treatment_settings``, and are applied to every row. Then
       the experiment stops when the algorithm cannot use the treated
       features, such as logistic regression with a missing value left;
    4. with a ``tune`` section, ``tuner`` runs the trials: each is a fit
       on the training rows with the trial's hyperparameters in place of
       the tuned ones, scored by the tune metric on the validation rows,
       and the best trial's hyperparameters replace the tuned ones;
    5. the algorithm is fitted on the training rows, with the
       hyperparameters handed over unchanged plus the seed, and for
       LightGBM the monotonic directions and early stopping on the
       validation rows (the WoE model and the IV model take no
       hyperparameters, and the log says so when some are given);
    6. every row is scored; with ``calibrate`` on, a calibration by
       ``calibration_method`` is fitted on the model's predictions for the
       validation rows, and on nothing else, and applied to the predictions
       of every row;
    7. the metrics table (``metrics_table``) is worked out for each row
       set, and for each level of each column the ``segments`` setting
       names, with precision, recall, F1 and accuracy at each of the
       ``thresholds``, and the lift and capture rate at each of the
       ``top_shares`` (``DEFAULT_TOP_SHARES`` when the setting is not
       given); with calibration on, before and after it;
    8. the lift and calibration tables by decile (``lift_table``,
       ``calibration_table``), the top shares table (``top_shares_table``)
       and the confusion matrix at each threshold and top share
       (``confusion_matrix_table``) are worked out for each row set, the
       importance table (``importance_table``) on the test rows, and the
       plots are drawn, with no display; for LightGBM, its built-in
       importance (``lightgbm_importance_table``) and its plot too.

    In steps 7 and 8, each metric, table and plot is worked out through
    ``try_output``, so one that raises does not stop the experiment: a
    metric that fails is missing for the rows it failed on, a table or plot
    that fails is not written, nor a plot drawn from a table that failed,
    and every other output is still written. The metrics table as a whole
    is worked out and written through ``try_output`` too, named
    ``metrics.csv``: when it raises outside a single metric, such as in
    learning a segment's levels, or as it is written, ``metrics.csv`` is
    not written, the main metric's line gives it as missing, and None is
    returned in place of the table. The log has a line for each
    output that failed and ends with their count, and the record holds
    their tracebacks as ``failed_outputs.txt``. Everything before step 7
    still stops the experiment when it raises, and so does an interrupt.

    After step 8, the log gives the lift table of the test rows (the
    ``LOGGED_LIFT_COLUMNS`` of ``lift_by_decile.csv``), then one line with
    the main metric on all the test rows and on all the validation rows,
    both before calibration. Only the lines of the outputs that failed, if
    any, come after them, their count last.

    The record folder then holds ``settings.yaml``, ``treatment.json``,
    the model (``model.pkl``, or for the WoE model and the IV model their
    readable tables, ``model.json``), for logistic regression and the
    scorecard its coefficients (``coefficients.csv``), for the scorecard its
    points for each level of each feature, scaled by the ``scorecard``
    settings (``points.csv``), with calibration on the calibration
    beside it (``calibration.json``), ``metrics.csv``,
    ``lift_by_decile.csv``, ``top_shares.csv``, ``confusion_matrix.csv``,
    ``calibration_by_decile.csv``,
    ``importance.csv``, the plots ``roc.png``, ``precision_recall.png``,
    ``calibration_by_decile.png``, ``class_predictions.png``,
    ``lift_by_decile.png``, ``cumulative_gains.png`` and
    ``importance.png``, for LightGBM ``lightgbm_importance.csv`` and
    ``lightgbm_importance.png``, ``log.txt``, whose
    lines are printed as they are written, ``run_facts.yaml``: what is needed to repeat the
    experiment (both seeds, the git commit, the versions of Python and of the
    pinned runtime packages, the table and its row count, the features the
    model was fitted on, each row set's row count and target rate, and the
    start time, end time and run time), and with a ``tune`` section the
    table of trials, ``trials.csv``. ``git_commit`` is passed in, because a
    job has no git repository; when it is None, the run facts say so.
    ``tuner`` is the plain random search (``random_search``) unless another
    function with the same arguments and return is given, such as
    Snowflake's tuner. Each check before fitting raises a ValueError with one
    line that names the column or the row set at fault, and so does a
    segment, or a date column of a split by dates, that is not in ``df``.
    """
    started = datetime.now(UTC)
    _check_settings_and_table(settings, df)
    folder = start_record(record_folder, settings)
    table_rows = len(df)
    df, row_sets, y = _row_sets_of_rows(settings, df, folder)
    training, validation = row_sets == "training", row_sets == "validation"
    learned_steps, x = _treatment(settings, df, y, training, folder)
    model = _fitted_model(settings, x, y, training, validation, learned_steps, tuner, folder)
    predictions = pd.Series(predict(settings["algorithm"], model, x), index=df.index)
    calibrated = None
    if settings.get("calibrate", False):
        calibrated = _calibrate(settings, predictions, y, validation, folder)
    failures = []
    metrics = try_output(
        METRICS_FILE,
        lambda: _write_metrics_table(folder, settings, df, row_sets, y, predictions, calibrated, failures),
        failures,
    )
    test_features = df.loc[row_sets == "test", settings["features"]]
    tables = _evaluation_tables(
        settings, row_sets, y, predictions, calibrated, model, learned_steps, test_features, failures
    )
    _write_tables(folder, tables)
    _write_prediction_plots(folder, row_sets, y, predictions, failures)
    _write_table_plots(folder, tables, failures)
    if settings["algorithm"] == "lightgbm":
        _write_lightgbm_importance(folder, model, test_features, learned_steps, settings["seed"], failures)
    if tables[LIFT_FILE] is not None:
        _log_test_lift(folder, tables[LIFT_FILE], calibrated is not None)
    log_line(folder, _main_metric_line(metrics, settings["main_metric"], calibrated is not None))
    _log_failures(folder, failures)
    write_run_facts(folder, _run_facts(settings, git_commit, table_rows, list(x.columns), row_sets, y, started))
    return metrics


def _check_settings_and_table(settings: dict, df: pd.DataFrame) -> None:
    """Check the settings, then the table (the target, the key, the listed features), then that each segment is in it."""
    check_experiment_settings(settings)
    check_table(df, settings)
    _check_columns_exist(df, settings.get("segments", []))


def _row_sets_of_rows(settings: dict, df: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Assign each row to a row set, log the row sets, check them, and return the rows kept, their row sets and target.

    A split by dates leaves out the rows in no date range and the rows with
    a missing date, and its log line counts them. The target is returned as
    0/1 integers.
    """
    row_sets = assign_row_sets(df, settings["split"], settings["key"], settings.get("date"))
    kept = row_sets.notna()
    y = df.loc[kept, settings["target"]].astype("int64")
    log_line(folder, _row_sets_line(row_sets[kept], y, settings))
    if settings["split"]["method"] == "dates":
        log_line(folder, _left_out_line(df[settings["date"]], kept))
    df, row_sets = df[kept], row_sets[kept]
    check_row_sets(df, settings, row_sets)
    return df, row_sets, y


def _treatment(
    settings: dict, df: pd.DataFrame, y: pd.Series, training: pd.Series, folder: Path
) -> tuple[list[dict], pd.DataFrame]:
    """Learn the treatment steps from the training rows, write and log them, and return them and every row treated.

    The experiment stops when the algorithm cannot use the treated features.
    """
    features = settings["features"]
    treatment_settings = settings.get("treatment_settings", {})
    learned_steps = learn_treatment(df.loc[training, features], settings["treatment"], y[training], treatment_settings)
    write_treatment(folder, learned_steps)
    x = apply_treatment(df[features], learned_steps)
    steps = ", ".join(settings["treatment"]) or "none"
    log_line(folder, f"Treatment steps learned from the training rows: {steps}.")
    check_features(settings["algorithm"], x)
    return learned_steps, x


def _fitted_model(
    settings: dict,
    x: pd.DataFrame,
    y: pd.Series,
    training: pd.Series,
    validation: pd.Series,
    learned_steps: list[dict],
    tuner: Callable,
    folder: Path,
):
    """Tune when the settings ask, fit the model on the training rows, write it and what it is read by, and return it.

    The record gets the model, for logistic regression and the scorecard
    the coefficients, for the scorecard the points table, and the log the
    lines on the fit.
    """
    algorithm = settings["algorithm"]
    hyperparameters = settings["hyperparameters"]
    if "tune" in settings:
        hyperparameters = _tune(settings, x, y, training, validation, learned_steps, tuner, folder)
    model = _fit(settings, hyperparameters, x, y, training, validation, learned_steps)
    write_model(folder, model)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")
    if algorithm in ["logistic", "scorecard"]:
        write_coefficients(folder, logistic_model.coefficients(model))
    if algorithm == "scorecard":
        _write_points(settings["scorecard"], model, learned_steps[-1]["learned"], folder)
    for line in _fit_lines(settings, model):
        log_line(folder, line)
    return model


def _write_metrics_table(
    folder: Path,
    settings: dict,
    df: pd.DataFrame,
    row_sets: pd.Series,
    y: pd.Series,
    predictions: pd.Series,
    calibrated: pd.Series | None,
    failures: list[dict],
) -> pd.DataFrame:
    """Work out the metrics table, with the thresholds, the top shares, the segments and the fewest rows of a segment's
    level the settings give, write it as ``metrics.csv`` and return it.

    A metric that raises is missing, and added to ``failures``.
    """
    thresholds, min_rows = settings.get("thresholds", []), settings.get("min_segment_rows", MIN_SEGMENT_ROWS)
    segments = df[settings.get("segments", [])]
    top_shares = settings.get("top_shares", DEFAULT_TOP_SHARES)
    metrics = metrics_table(row_sets, y, predictions, thresholds, segments, min_rows, calibrated, failures, top_shares)
    write_metrics(folder, metrics)
    return metrics


def _evaluation_tables(
    settings: dict,
    row_sets: pd.Series,
    y: pd.Series,
    predictions: pd.Series,
    calibrated: pd.Series | None,
    model,
    learned_steps: list[dict],
    test_features: pd.DataFrame,
    failures: list[dict],
) -> dict[str, pd.DataFrame | None]:
    """Work out the lift, top shares, confusion matrix, calibration and importance tables, and return each by its file
    name, or None for one that failed.

    ``calibrated`` holds the calibrated predictions, or None with
    calibration off. Only the calibration table shows them, beside the
    predictions before calibration; every other table is of the model's
    predictions before calibration.

    The importance shuffles each feature of ``test_features``, the test
    rows as the table holds them, before the treatment steps, so a feature
    is shuffled whole however many columns its treatment makes; the
    shuffled rows are treated and scored as every row is.

    Each table is worked out through ``try_output``, named by its file: one
    that raises is None and is added to ``failures``.
    """
    thresholds, top_shares = settings.get("thresholds", []), settings.get("top_shares", DEFAULT_TOP_SHARES)

    def score_rows(rows: pd.DataFrame):
        return predict(settings["algorithm"], model, apply_treatment(rows, learned_steps))

    return {
        LIFT_FILE: try_output(LIFT_FILE, lambda: lift_table(row_sets, y, predictions), failures),
        TOP_SHARES_FILE: try_output(
            TOP_SHARES_FILE, lambda: top_shares_table(row_sets, y, predictions, top_shares), failures
        ),
        CONFUSION_MATRIX_FILE: try_output(
            CONFUSION_MATRIX_FILE,
            lambda: confusion_matrix_table(row_sets, y, predictions, thresholds, top_shares),
            failures,
        ),
        CALIBRATION_TABLE_FILE: try_output(
            CALIBRATION_TABLE_FILE, lambda: calibration_table(row_sets, y, predictions, calibrated), failures
        ),
        IMPORTANCE_FILE: try_output(
            IMPORTANCE_FILE, lambda: importance_table(score_rows, test_features, y, settings["seed"]), failures
        ),
    }


def _write_tables(folder: Path, tables: dict[str, pd.DataFrame | None]) -> None:
    """Write each table of ``tables`` into the record under its file name, leaving out a table that is None."""
    for file_name, table in tables.items():
        if table is not None:
            write_table(folder, file_name, table)


def _write_prediction_plots(
    folder: Path, row_sets: pd.Series, y: pd.Series, predictions: pd.Series, failures: list[dict]
) -> None:
    """Draw the plots of the predictions before calibration, the ROC, precision-recall and class predictions plots,
    and write them into the record.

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

    Each is worked out through ``try_output``: one that raises is not
    written and is added to ``failures``, and the plot is not drawn when
    the table failed.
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


def _fit(
    settings: dict,
    hyperparameters: dict,
    x: pd.DataFrame,
    y: pd.Series,
    training: pd.Series,
    validation: pd.Series,
    learned_steps: list[dict],
):
    """Fit the experiment's algorithm with these hyperparameters on the training rows, and return the model.

    For LightGBM, the fit takes the monotonic directions, and early stopping
    on the validation rows when ``early_stopping_rounds`` applies. The WoE
    model and the IV model are built from the woe step's learned values in
    ``learned_steps``.
    """
    return fit_model(
        settings["algorithm"],
        x[training],
        y[training],
        hyperparameters,
        settings["seed"],
        settings.get("monotonic"),
        settings.get("early_stopping_rounds"),
        x[validation],
        y[validation],
        learned_steps,
    )


def _tune(
    settings: dict,
    x: pd.DataFrame,
    y: pd.Series,
    training: pd.Series,
    validation: pd.Series,
    learned_steps: list[dict],
    tuner: Callable,
    folder: Path,
) -> dict:
    """Run the tuner's trials, write the table of trials and its log line, and return the hyperparameters to fit with.

    Each trial is a fit on the training rows (``_fit``) with the trial's
    hyperparameters in place of those of the ``hyperparameters`` setting,
    scored by the tune metric on the validation rows. The hyperparameters
    returned are those of the setting, with the best trial's in place of
    the tuned ones.
    """
    tune = settings["tune"]

    def score(trial: dict) -> float:
        model = _fit(settings, settings["hyperparameters"] | trial, x, y, training, validation, learned_steps)
        predictions = pd.Series(predict(settings["algorithm"], model, x[validation]), index=x.index[validation])
        return _metric(tune["metric"], y[validation], predictions)

    higher_is_better = HIGHER_IS_BETTER[tune["metric"]]
    best, trials = tuner(score, tune["ranges"], tune["trials"], tune["search"], settings["seed"], higher_is_better)
    write_trials(folder, trials)
    best_score = trials["score"].max() if higher_is_better else trials["score"].min()
    values = ", ".join(f"{name} {_value_text(value)}" for name, value in best.items())
    log_line(
        folder,
        f"Tuned with {len(trials):,} trials of {tune['search']} search, each scored by {tune['metric']} on the "
        f"validation rows: the best scored {best_score:.4f}, with {values}.",
    )
    return settings["hyperparameters"] | best


def _value_text(value) -> str:
    """A hyperparameter's value as the log writes it: an integer whole, any other number to 4 significant digits."""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _left_out_line(dates: pd.Series, kept: pd.Series) -> str:
    """The log line of a split by dates that counts the rows left out: outside every date range, or with a missing date."""
    n_missing = int(dates.isna().sum())
    return (
        f"Rows left out of every row set: {(~kept).sum() - n_missing:,} outside every date range "
        f"and {n_missing:,} with a missing date."
    )


def _row_sets_line(row_sets: pd.Series, y: pd.Series, settings: dict) -> str:
    """The log line that gives each row set's row count and target rate, and how the rows were assigned to them."""
    parts = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        rate = y[in_set].mean() if in_set.any() else float("nan")
        parts.append(f"{in_set.sum():,} {row_set} rows (target rate {rate:.3f})")
    split = settings["split"]
    by = split.get("by", settings["key"])
    if split["method"] == "random":
        return f"Row sets by the hash of {by!r}: {', '.join(parts)}."
    line = f"Row sets by the dates in {settings['date']!r}: {', '.join(parts)}."
    if split["validation"] == "sample":
        line += f" The validation rows are a sample of the training range, by the hash of {by!r}."
    return line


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

    ``row_sets`` holds the rows of the row sets only, so the rows a split by
    dates left out are the table's other rows. A split by dates with a
    validation range has no split seed: it is None. The experiment ends now:
    its end time is taken here, and its run time is the seconds from
    ``started``. Both times are UTC, to the second.
    """
    ended = datetime.now(UTC)
    return {
        "seed": settings["seed"],
        "split_seed": settings["split"].get("seed"),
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
        "rows_left_out": table_rows - len(row_sets),
        "started": started.isoformat(timespec="seconds"),
        "ended": ended.isoformat(timespec="seconds"),
        "run_time_seconds": round((ended - started).total_seconds(), 1),
    }


def _fit_lines(settings: dict, model) -> list[str]:
    """The log lines on what the fit used and did not: hyperparameters, monotonic directions and early stopping.

    LightGBM's lines are its own (``lightgbm_model.fit_lines``). The WoE
    model and the IV model take no hyperparameters, so any given them get a
    line saying they were not used. Only LightGBM uses the ``monotonic`` and
    ``early_stopping_rounds`` settings, so either given to another algorithm
    gets a line saying it was not used.
    """
    algorithm = settings["algorithm"]
    if algorithm == "lightgbm":
        return lightgbm_model.fit_lines(
            model, settings["hyperparameters"], settings.get("monotonic"), settings.get("early_stopping_rounds")
        )
    lines = []
    if algorithm in NOTHING_TO_TUNE and settings["hyperparameters"]:
        unused = ", ".join(settings["hyperparameters"])
        lines.append(f"The {algorithm} model takes no hyperparameters: {unused} not used.")
    if "monotonic" in settings:
        lines.append(
            f"The setting 'monotonic' was not used: only lightgbm takes monotonic directions, not {algorithm}."
        )
    if "early_stopping_rounds" in settings:
        lines.append(f"The setting 'early_stopping_rounds' was not used: only lightgbm stops early, not {algorithm}.")
    return lines


def _write_points(scaling: dict, model, woe_learned: dict, folder: Path) -> None:
    """Write the scorecard's points table, from its coefficients and the woe step's learned values, and its log line.

    ``scaling`` is the ``scorecard`` settings section.
    """
    write_points(folder, scorecard_model.points(logistic_model.coefficients(model), woe_learned, scaling))
    log_line(
        folder,
        f"Points for each level of each feature written to points.csv: {scaling['base_points']} points at odds of "
        f"{scaling['base_odds']} to 1 of the other class against the positive class, and "
        f"{scaling['points_to_double_odds']} more points each time the odds double.",
    )


def _calibrate(settings: dict, predictions: pd.Series, y: pd.Series, validation: pd.Series, folder: Path) -> pd.Series:
    """Fit the calibration on the model's predictions for the validation rows, write it and its log line, and return
    the calibrated predictions of every row.

    The method is the ``calibration_method`` setting, sigmoid when it is not given.
    """
    method = settings.get("calibration_method", DEFAULT_CALIBRATION_METHOD)
    calibration = fit_calibration(predictions[validation], y[validation], method)
    write_calibration(folder, calibration)
    log_line(
        folder,
        f"Calibrated by {method}, fitted on the model's predictions for the {validation.sum():,} validation rows, "
        "and applied to the predictions of every row.",
    )
    return pd.Series(apply_calibration(predictions, calibration), index=predictions.index)


def _log_test_lift(folder: Path, lift: pd.DataFrame, calibrated: bool) -> None:
    """Log the lift table of the test rows: a line that names it, then a line per decile, with the columns of
    ``LOGGED_LIFT_COLUMNS`` and every rate, lift and share to three decimals.

    The values are those of ``lift_by_decile.csv``, of the predictions before
    calibration; when ``calibrated``, the first line says so.
    """
    which = ", before calibration" if calibrated else ""
    log_line(folder, f"The lift table of the test rows{which}:")
    test = lift.loc[lift["row_set"] == "test", LOGGED_LIFT_COLUMNS]
    for line in test.to_string(index=False, float_format="{:.3f}".format, na_rep="missing").splitlines():
        log_line(folder, line)


def _main_metric_line(metrics: pd.DataFrame | None, main_metric: str, calibrated: bool) -> str:
    """The log line that gives the main metric on all the test rows, then on all the validation rows, of the
    predictions before calibration.

    The test rows judge a model; the validation rows beside them show
    overfitting. The calibration is fitted on the validation rows, so its
    metrics there are not those an experiment is compared by. When
    ``calibrated``, the line says the metric is from before calibration. A
    value that is missing, such as one that failed, or both when the
    metrics table failed (``metrics`` None), is given as ``missing``.
    """
    which = "the main metric, before calibration" if calibrated else "the main metric"
    test, validation = (
        _metric_text(main_metric_value(metrics, main_metric, row_set)) for row_set in ["test", "validation"]
    )
    return f"{main_metric} on the test rows: {test}, on the validation rows: {validation} ({which})."


def _metric_text(value: float) -> str:
    """A metric's value to four decimals for the log, or ``missing``."""
    return "missing" if pd.isna(value) else f"{value:.4f}"


def _log_failures(folder: Path, failures: list[dict]) -> None:
    """Log each output of the evaluation that failed, then how many failed, and write their tracebacks into the record.

    ``failures`` is the list ``try_output`` filled. Each output that failed
    gets one line, with the first line of its error; a metric that failed
    on several groups of rows (row sets, segments' levels, before and after
    calibration) gets one line that counts them, with the first one's
    error. The last line counts the outputs that failed, and the full
    tracebacks go into ``failed_outputs.txt``. With no failure, nothing is
    logged or written.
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
