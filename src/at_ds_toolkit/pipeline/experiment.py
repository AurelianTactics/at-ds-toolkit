"""The experiment stage: one fit and evaluation of a model, from resolved settings and a DataFrame to a record."""

import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from ..eda.pandas_eda._helpers import _check_columns_exist
from . import lightgbm_model, logistic_model, scorecard_model
from .algorithms import check_features, fit_model, predict
from .calibration import calibrate_model
from .checks import check_row_sets, check_table
from .evaluation import METRIC_DIRECTIONS, metric_value
from .evaluation_record import write_evaluation
from .record import (
    log_line,
    package_versions,
    start_record,
    write_coefficients,
    write_model,
    write_points,
    write_run_facts,
    write_treatment,
    write_trials,
)
from .row_sets import ROW_SETS, assign_row_sets
from .settings import NOTHING_TO_TUNE, check_experiment_settings, fill_experiment_defaults
from .treatment import apply_treatment, learn_treatment
from .tuning import random_search

# What the run facts give as the git commit when none was passed in.
NO_GIT_COMMIT = "(none passed)"


def run_experiment(
    settings: dict,
    df: pd.DataFrame,
    record_folder: str | Path,
    git_commit: str | None = None,
    tuner: Callable = random_search,
) -> pd.DataFrame | None:
    """Run one experiment on the rows of ``df``, write its record into ``record_folder``, and return its metrics table,
    or None when the metrics table failed.

    ``settings`` is the experiment's resolved settings, or settings written
    in code, such as a test's or a notebook's. They are checked first by
    ``check_experiment_settings``, then given the default of each setting
    they leave out that has one (``fill_experiment_defaults``), which
    changes nothing in resolved settings, and the table is checked next by
    ``check_table`` (the target, the key, the key among the features or
    the segments, the listed features); a fault
    stops the experiment before any file is written. Then, in order:

    1. the record folder is made and the settings, their defaults filled,
       written into it;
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
    6. with ``calibrate`` on, the fitted model, the base model, is wrapped
       in scikit-learn's ``CalibratedClassifierCV`` around it frozen
       (``calibrate_model``), by ``calibration_method``, fitted on the
       validation rows and on nothing else, and that calibrated model is
       the model from then on. What reads the model itself rather than
       scoring rows, the coefficients and LightGBM's built-in importance,
       is given the fitted model, so it is of the base model;
    7. the model, calibrated or not, is saved (``write_model``) and scores
       every row, and its predictions are the only ones evaluated;
    8. the evaluation part of the record is written by
       ``write_evaluation``: the metrics table, the evaluation tables and
       their plots, for LightGBM its built-in importance, and the log's
       lift table of the test rows, main metric line and list of the
       outputs that failed. Each of these outputs fails alone, as its
       docstring says, so the experiment still ends as finished.

    Everything before step 8 stops the experiment when it raises, and so
    does an interrupt.

    The record folder then holds ``settings.yaml``, ``treatment.json``,
    the model (``model.pkl``, with calibration on the calibrated model, or
    for the WoE model and the IV model their readable tables,
    ``model.json``), for logistic regression and the scorecard its
    coefficients (``coefficients.csv``), for the scorecard its points for
    each level of each feature, scaled by the ``scorecard`` settings
    (``points.csv``), the files ``write_evaluation`` writes, ``log.txt``, whose
    lines are printed as they are written, ``run_facts.yaml``: what is needed to repeat the
    experiment (both seeds, the git commit, the versions of Python and of the
    pinned runtime packages, the table and its row count, the features the
    model was fitted on and the dtype of each, each row set's row count and target rate, and the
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
    check_experiment_settings(settings)
    settings = fill_experiment_defaults(settings)
    _check_table(settings, df)
    folder = start_record(record_folder, settings)
    table_rows = len(df)
    df, row_sets, y = _row_sets_of_rows(settings, df, folder)
    training, validation = row_sets == "training", row_sets == "validation"
    learned_steps, x = _treatment(settings, df, y, training, folder)
    fitted_model = _fitted_model(settings, x, y, training, validation, learned_steps, tuner, folder)
    model = _calibrate(settings, fitted_model, x, y, validation, folder) if settings["calibrate"] else fitted_model
    write_model(folder, model)
    predictions = pd.Series(predict(settings["algorithm"], model, x), index=df.index)
    metrics = write_evaluation(folder, settings, df, row_sets, y, predictions, model, fitted_model, learned_steps)
    write_run_facts(folder, _run_facts(settings, git_commit, table_rows, x.dtypes, row_sets, y, started))
    return metrics


def _check_table(settings: dict, df: pd.DataFrame) -> None:
    """Check the table (the target, the key, the key among the features or segments, the listed features), then
    that each segment is in it."""
    check_table(df, settings)
    _check_columns_exist(df, settings["segments"])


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
    learned_steps = learn_treatment(
        df.loc[training, features], settings["treatment"], y[training], settings["treatment_settings"]
    )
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
    """Tune when the settings ask, fit the model on the training rows, write what it is read by, and return it.

    The record gets, for logistic regression and the scorecard the
    coefficients, for the scorecard the points table, and the log the lines
    on the fit. The model itself is written by ``run_experiment``, once it
    is calibrated when the settings ask.
    """
    algorithm = settings["algorithm"]
    hyperparameters = settings["hyperparameters"]
    if "tune" in settings:
        hyperparameters = _tune(settings, x, y, training, validation, learned_steps, tuner, folder)
    model = _fit(settings, hyperparameters, x, y, training, validation, learned_steps)
    log_line(folder, f"Fitted {algorithm} on {training.sum():,} training rows with seed {settings['seed']}.")
    if algorithm in ["logistic", "scorecard"]:
        write_coefficients(folder, logistic_model.coefficients(model))
    if algorithm == "scorecard":
        _write_points(settings["scorecard"], model, learned_steps[-1]["learned"], folder)
    for line in _fit_lines(settings, model):
        log_line(folder, line)
    return model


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
        return metric_value(tune["metric"], y[validation], predictions)

    higher_is_better = METRIC_DIRECTIONS[tune["metric"]] == "higher"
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
    if split["method"] == "random":
        return f"Row sets by the hash of {split['by']!r}: {', '.join(parts)}."
    line = f"Row sets by the dates in {settings['date']!r}: {', '.join(parts)}."
    if split["validation"] == "sample":
        line += f" The validation rows are a sample of the training range, by the hash of {split['by']!r}."
    return line


def _run_facts(
    settings: dict,
    git_commit: str | None,
    table_rows: int,
    fitted_dtypes: pd.Series,
    row_sets: pd.Series,
    y: pd.Series,
    started: datetime,
) -> dict:
    """The run facts of the record: what is needed to repeat the experiment and to know what it ran on.

    ``fitted_dtypes`` is the dtype of each treated column the model was
    fitted on, by its name: the run facts give the names, and each name
    with its dtype's name, such as ``category`` or ``int64``, which the
    register stage builds the model's signature from.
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
        "features": list(fitted_dtypes.index),
        "feature_dtypes": {name: str(dtype) for name, dtype in fitted_dtypes.items()},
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


def _calibrate(
    settings: dict, model, x: pd.DataFrame, y: pd.Series, validation: pd.Series, folder: Path
) -> CalibratedClassifierCV:
    """Calibrate the fitted model on the validation rows, and on nothing else, log it, and return the calibrated model.

    The method is the ``calibration_method`` setting, and ``x`` holds the
    treated features of every row.
    """
    method = settings["calibration_method"]
    calibrated_model = calibrate_model(model, x[validation], y[validation], method)
    log_line(
        folder,
        f"Calibrated by {method}, scikit-learn's CalibratedClassifierCV around the frozen fitted model, fitted on "
        f"the {validation.sum():,} validation rows: the calibrated model is the model.",
    )
    return calibrated_model
