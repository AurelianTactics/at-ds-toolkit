"""Evaluation: the metrics, lift, top shares, confusion matrix, calibration and importance tables of an experiment's
predictions."""

import math
import traceback
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_curve

from ..eda.pandas_eda._helpers import ALL_ROWS, _auc, _column_levels
from .row_sets import ROW_SETS

# Each metric's direction: "higher" when a higher value is better, "lower" when a lower one is, None when neither is,
# for a number that only describes the rows. Adding a base metric is one entry here and one line in _metric_values;
# adding a metric at each threshold or at each top share is one entry in its dict below and two lines in the loop over
# the thresholds or the top shares in _metric_values, one naming it and one working it out.
# The base metrics of the metrics table, in its order, before the metrics at each threshold and each top share.
METRIC_DIRECTIONS = {
    "auc": "higher",
    "gini": "higher",
    "ks": "higher",
    "log_loss": "lower",
    "brier_score": "lower",
    "average_precision": "higher",
    "baseline": None,
    "mean_prediction": None,
    "accuracy_always_no": None,
    "ece": "lower",
    "target_rate_rises": "lower",
}
# The metrics given at each threshold, in their order, named by threshold_metric_name.
THRESHOLD_METRIC_DIRECTIONS = {
    "precision": "higher",
    "recall": "higher",
    "f1": "higher",
    "accuracy": "higher",
}
# The metrics given at each top share, in their order, named by top_share_metric_name.
TOP_SHARE_METRIC_DIRECTIONS = {
    "lift": "higher",
    "capture_rate": "higher",
}

# The metrics that can score a tuning trial, in their order; tuning reads each one's direction from METRIC_DIRECTIONS.
TUNE_METRICS = ["auc", "gini", "ks", "log_loss", "brier_score", "average_precision"]

# The values of the metrics table's calibration column: which predictions a row's metric is of.
BEFORE_CALIBRATION = "before"
AFTER_CALIBRATION = "after"

# The level rules' numbers for a segment's levels: its most frequent values, or the buckets of a numeric column.
SEGMENT_TOP_N = 10
SEGMENT_BUCKETS = 10

# The z of a 95% interval, the lift interval's: 1.96 standard errors either side.
WILSON_Z = 1.96

# The fewest rows a top share holds, unless its row set has fewer.
TOP_SHARE_FEWEST_ROWS = 10
# The columns of the top shares table, in its order.
TOP_SHARES_COLUMNS = [
    "row_set",
    "top_share",
    "n",
    "share",
    "n_positive",
    "target_rate",
    "lift",
    "lift_low",
    "lift_high",
    "capture_rate",
    "mean_prediction",
]
# The columns of the confusion matrix table, in its order.
CONFUSION_MATRIX_COLUMNS = [
    "row_set",
    "cut",
    "cut_value",
    "n",
    "true_positives",
    "false_positives",
    "false_negatives",
    "true_negatives",
]

# How many times the importance table shuffles each feature's values.
IMPORTANCE_SHUFFLES = 5


def try_output(name: str, work_out: Callable, failures: list[dict] | None):
    """Call ``work_out``, which takes no arguments, and return what it returns; when it raises, note the failure and
    return None.

    This is how an output of the evaluation, a metric, a table or a plot,
    fails alone: the experiment goes on without it. ``name`` is how the log
    names the output, such as ``lift_by_decile.csv`` or ``metric auc``. A
    failure is added to ``failures`` as a dict of the output's ``name``, the
    ``error`` raised and its full ``traceback`` as text; the experiment logs
    them and writes the tracebacks into the record.

    With ``failures`` None, as when a table function is called on its own
    in a notebook, the error is raised as it would be without this
    function. An interrupt is not an ``Exception``, so it always stops the
    experiment.
    """
    if failures is None:
        return work_out()
    try:
        return work_out()
    # An output of the evaluation fails alone, so every exception is caught; an interrupt still stops the experiment.
    except Exception as error:  # noqa: BLE001
        failures.append({"name": name, "error": error, "traceback": traceback.format_exc()})
        return None


def threshold_metric_name(metric: str, threshold: float) -> str:
    """Return the name of a metric at a threshold, ``<metric>_at_<threshold>``, such as ``precision_at_0.5``.

    The threshold is written as Python writes the number.
    """
    return f"{metric}_at_{threshold}"


def top_share_metric_name(metric: str, share: float) -> str:
    """Return the name of a metric at a top share, ``<metric>_top_<share>``, such as ``lift_top_0.1``.

    The share is written as Python writes the number.
    """
    return f"{metric}_top_{share}"


def metric_direction(name: str) -> str | None:
    """Return the direction of a metric of the metrics table, by its name: ``"higher"``, ``"lower"`` or None.

    A base metric, such as ``auc`` or ``baseline``, has its direction in
    ``METRIC_DIRECTIONS``. A metric at a threshold or at a top share, such
    as ``precision_at_0.5`` or ``lift_top_0.1``, has its family's, from
    ``THRESHOLD_METRIC_DIRECTIONS`` or ``TOP_SHARE_METRIC_DIRECTIONS``. A
    name that is no metric's has None, as a metric with no direction does.
    """
    if name in METRIC_DIRECTIONS:
        return METRIC_DIRECTIONS[name]
    # Each family's name with the number left off, such as precision_at_ or lift_top_.
    for metric, direction in THRESHOLD_METRIC_DIRECTIONS.items():
        if name.startswith(threshold_metric_name(metric, "")):
            return direction
    for metric, direction in TOP_SHARE_METRIC_DIRECTIONS.items():
        if name.startswith(top_share_metric_name(metric, "")):
            return direction
    return None


def metric_names(thresholds: list[float], top_shares: list[float]) -> list[str]:
    """Return the names of the metrics table's metrics, in its order, with the metrics at each threshold and at each
    top share.

    The names are those of ``METRIC_DIRECTIONS``, then those of
    ``THRESHOLD_METRIC_DIRECTIONS`` at each threshold, in the order given,
    such as ``precision_at_0.5`` (``threshold_metric_name``), then those of
    ``TOP_SHARE_METRIC_DIRECTIONS`` at each of ``top_shares``, in the order
    given, such as ``lift_top_0.1`` (``top_share_metric_name``). Either list
    may be empty. Both take no default here: an experiment's resolved
    settings hold them (ADR 0007).
    """
    at_thresholds = [
        threshold_metric_name(metric, threshold) for threshold in thresholds for metric in THRESHOLD_METRIC_DIRECTIONS
    ]
    at_top_shares = [
        top_share_metric_name(metric, share) for share in top_shares for metric in TOP_SHARE_METRIC_DIRECTIONS
    ]
    return list(METRIC_DIRECTIONS) + at_thresholds + at_top_shares


def metrics_table(
    row_sets: pd.Series,
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float],
    top_shares: list[float],
    segments: pd.DataFrame | None,
    min_rows: int,
    calibrated: pd.Series | None = None,
    failures: list[dict] | None = None,
) -> pd.DataFrame:
    """Return the long metrics table of the predictions: one row per row set, segment, level, calibration and metric.

    ``row_sets`` holds each row's row set, ``target`` its class as 0/1
    integers and ``predictions`` the predicted chance of the positive
    class; the three are matched by their index. ``calibrated``, when
    given, holds the calibrated predictions, matched by the index too: the
    table then gives every metric of the predictions before calibration,
    then every metric of the calibrated ones, in the same order. The metrics are those of
    ``METRIC_DIRECTIONS``, then precision, recall, F1 and accuracy at each of
    ``thresholds``, then the lift and the capture rate at each of
    ``top_shares``; each may be an empty list. ``thresholds``,
    ``top_shares``, ``segments`` and ``min_rows`` take no default here: an
    experiment gives them from its resolved settings, which hold every
    default (ADR 0007). A row is predicted to be of the positive class when its
    prediction is at or above the threshold; precision, recall and F1 are of
    the positive class, and F1 is 0 at a threshold no row reaches. The ECE
    and the target rate rises use the deciles (``deciles``) of the rows'
    predictions before calibration, after calibration too, as the
    calibration table does. A top share holds the rows ``top_shares_table``
    gives it, and its lift and capture rate are those of that table, but
    missing when it holds more rows than the ``ceil(share * n)`` it asks
    for: a top share raised to 10 rows or widened by a tie.

    The metrics are worked out for all the rows of each row set, the
    segment ``(all rows)``, then for each level of each column of
    ``segments``, a DataFrame matched by its index, or None for no
    segments. A column's levels follow
    the level rules (its 10 most frequent values, or a numeric column's
    values or at most 10 equal-frequency buckets, then ``(other)`` and
    ``(missing)``), learned once from all the rows of ``row_sets``, so a
    level means the same in every row set, and every row set lists every
    level, with no rows or some.

    Every metric of rows that do not hold both classes is missing, and so is
    every metric of a level with fewer than ``min_rows`` rows (all the rows
    of a row set have no minimum), and precision at a threshold no row
    reaches. A missing metric raises nothing, and its row counts are still
    given.

    ``failures``, when given, is a list that a metric which raises is added
    to (``try_output``), named as in ``metric auc``, once for each group of
    rows it failed on; the metric is then missing for those rows, and every
    other metric is still given. With ``failures`` None, such an error is
    raised.

    The columns:
    - ``row_set``: ``training``, ``validation`` or ``test``, in that order;
    - ``segment`` and ``level``: the segment's column and level as text,
      both ``(all rows)`` for all the rows of the row set; the segments in
      the order of the columns of ``segments``, each level in level order;
    - ``calibration``: which predictions were scored, ``before`` calibration
      or ``after`` it; only ``before`` when ``calibrated`` is not given;
    - ``metric``: the metric's name, as ``metric_names`` gives them, in that order;
    - ``value``: the metric's value;
    - ``n`` and ``n_positive``: the count of rows and of positive-class rows.
    """
    target = target.loc[row_sets.index]
    scored = {
        calibration: chances.loc[row_sets.index] for calibration, chances in _before_and_after(predictions, calibrated)
    }
    segment_levels = {}
    if segments is not None:
        segments = segments.loc[row_sets.index]
        segment_levels = {name: _column_levels(segments, name, SEGMENT_TOP_N, SEGMENT_BUCKETS) for name in segments}
    rows = []
    for calibration, scored_predictions in scored.items():
        rows += _rows_of_predictions(
            row_sets,
            target,
            scored_predictions,
            thresholds,
            top_shares,
            segment_levels,
            min_rows,
            calibration,
            failures,
            scored[BEFORE_CALIBRATION],
        )
    return pd.DataFrame(rows)


def _before_and_after(predictions: pd.Series, calibrated: pd.Series | None) -> list[tuple[str, pd.Series]]:
    """The predictions to score, each beside its calibration value: those before calibration, then any calibrated ones."""
    scored = [(BEFORE_CALIBRATION, predictions)]
    if calibrated is not None:
        scored.append((AFTER_CALIBRATION, calibrated))
    return scored


def main_metric_value(metrics: pd.DataFrame | None, main_metric: str, row_set: str) -> float:
    """Return the main metric's value on all the rows of ``row_set``, such as ``"test"``, of the predictions before
    calibration.

    ``metrics`` is a metrics table, as ``metrics_table`` returns it, or None
    when an experiment's metrics table failed: the value is then missing.
    The calibration is fitted on the validation rows, so the metric before
    it is the one experiments with and without calibration compare by.
    """
    if metrics is None:
        return math.nan
    is_main = (
        (metrics["row_set"] == row_set)
        & (metrics["segment"] == ALL_ROWS)
        & (metrics["calibration"] == BEFORE_CALIBRATION)
        & (metrics["metric"] == main_metric)
    )
    return metrics.loc[is_main, "value"].item()


def _rows_of_predictions(
    row_sets: pd.Series,
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float],
    top_shares: list[float],
    segment_levels: dict,
    min_rows: int,
    calibration: str,
    failures: list[dict] | None,
    uncalibrated: pd.Series,
) -> list[dict]:
    """The metrics table's rows of one set of predictions, before or after calibration: each row set, segment and level.

    ``segment_levels`` maps each segment's column to its rows' levels and
    the level order, as ``_column_levels`` gives them. ``uncalibrated``
    holds the predictions before calibration, whose deciles the ECE and the
    target rate rises use. A metric that raises is added to ``failures`` and
    missing (``_metric_values``).
    """
    rows = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        values = _metric_values(
            target[in_set], predictions[in_set], thresholds, top_shares, failures, uncalibrated[in_set]
        )
        rows += _rows_of(row_set, ALL_ROWS, ALL_ROWS, calibration, values, target[in_set])
        for name, (places, order) in segment_levels.items():
            for place, level in enumerate(order):
                in_level = in_set & (places == place)
                if in_level.sum() < min_rows:
                    values = dict.fromkeys(metric_names(thresholds, top_shares), math.nan)
                else:
                    values = _metric_values(
                        target[in_level],
                        predictions[in_level],
                        thresholds,
                        top_shares,
                        failures,
                        uncalibrated[in_level],
                    )
                rows += _rows_of(row_set, name, str(level), calibration, values, target[in_level])
    return rows


def _rows_of(
    row_set: str, segment: str, level: str, calibration: str, values: dict[str, float], target: pd.Series
) -> list[dict]:
    """The metrics table's rows of one row set and level of a segment: one per metric of values, with target's counts."""
    return [
        {
            "row_set": row_set,
            "segment": segment,
            "level": level,
            "calibration": calibration,
            "metric": metric,
            "value": value,
            "n": len(target),
            "n_positive": int(target.sum()),
        }
        for metric, value in values.items()
    ]


def _metric_values(
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float],
    top_shares: list[float],
    failures: list[dict] | None = None,
    uncalibrated: pd.Series | None = None,
) -> dict[str, float]:
    """Each metric of the predictions against the 0/1 target, by name: all missing unless the rows hold both classes.

    ``uncalibrated``, when given, holds the same rows' predictions before
    calibration, whose deciles the ECE and the target rate rises use, as
    the calibration table does; without it, the deciles are those of
    ``predictions``. Each metric is worked out through ``try_output``: one
    that raises is added to ``failures`` and missing, or with ``failures``
    None raises.
    """
    if target.nunique() < 2:
        return dict.fromkeys(metric_names(thresholds, top_shares), math.nan)
    if uncalibrated is None:
        uncalibrated = predictions
    values = {
        "auc": _value_or_missing("auc", failures, _auc, target, predictions),
        # The Gini works the AUC out again rather than reading the auc above, so that it is worked out, and fails,
        # on its own, as every other metric is.
        "gini": _value_or_missing("gini", failures, lambda: 2 * _auc(target, predictions) - 1),
        "ks": _value_or_missing("ks", failures, _ks, target, predictions),
        "log_loss": _value_or_missing("log_loss", failures, lambda: float(log_loss(target, predictions))),
        "brier_score": _value_or_missing("brier_score", failures, lambda: float(brier_score_loss(target, predictions))),
        "average_precision": _value_or_missing(
            "average_precision", failures, lambda: float(average_precision_score(target, predictions))
        ),
        "baseline": _value_or_missing("baseline", failures, lambda: float(target.mean())),
        "mean_prediction": _value_or_missing("mean_prediction", failures, lambda: float(predictions.mean())),
        "accuracy_always_no": _value_or_missing("accuracy_always_no", failures, lambda: 1 - float(target.mean())),
        "ece": _value_or_missing("ece", failures, _ece, target, predictions, uncalibrated),
        "target_rate_rises": _value_or_missing("target_rate_rises", failures, _target_rate_rises, target, uncalibrated),
    }
    for threshold in thresholds:
        precision = threshold_metric_name("precision", threshold)
        values[precision] = _value_or_missing(precision, failures, _precision_at, target, predictions, threshold)
        recall = threshold_metric_name("recall", threshold)
        values[recall] = _value_or_missing(recall, failures, _recall_at, target, predictions, threshold)
        f1 = threshold_metric_name("f1", threshold)
        values[f1] = _value_or_missing(f1, failures, _f1_at, target, predictions, threshold)
        accuracy = threshold_metric_name("accuracy", threshold)
        values[accuracy] = _value_or_missing(accuracy, failures, _accuracy_at, target, predictions, threshold)
    for share in top_shares:
        lift = top_share_metric_name("lift", share)
        values[lift] = _value_or_missing(lift, failures, _lift_top, target, predictions, share)
        capture_rate = top_share_metric_name("capture_rate", share)
        values[capture_rate] = _value_or_missing(capture_rate, failures, _capture_rate_top, target, predictions, share)
    return values


def _value_or_missing(metric: str, failures: list[dict] | None, work_out: Callable, *arguments) -> float:
    """Work out one metric, ``work_out(*arguments)``, through ``try_output``, named as in ``metric auc``, and return its
    value, or missing when it raised and was added to ``failures``."""
    value = try_output(f"metric {metric}", lambda: work_out(*arguments), failures)
    return math.nan if value is None else value


def _precision_at(target: pd.Series, predictions: pd.Series, threshold: float) -> float:
    """Of the rows predicted at or above the threshold, the share of the positive class; missing when no row is."""
    predicted_positive = predictions >= threshold
    n_predicted = int(predicted_positive.sum())
    return int(target[predicted_positive].sum()) / n_predicted if n_predicted else math.nan


def _recall_at(target: pd.Series, predictions: pd.Series, threshold: float) -> float:
    """Of the positive class's rows, the share predicted at or above the threshold."""
    return int(target[predictions >= threshold].sum()) / int(target.sum())


def _f1_at(target: pd.Series, predictions: pd.Series, threshold: float) -> float:
    """The F1 of the positive class at the threshold: ``2 * TP / (2 * TP + FP + FN)``, 0 when no row reaches it.

    A row is predicted positive when its prediction is at or above the
    threshold. The rows hold both classes, so the denominator is never 0.
    """
    predicted_positive = predictions >= threshold
    n_true_positive = int(target[predicted_positive].sum())
    n_false_positive = int(predicted_positive.sum()) - n_true_positive
    n_false_negative = int(target.sum()) - n_true_positive
    return 2 * n_true_positive / (2 * n_true_positive + n_false_positive + n_false_negative)


def _accuracy_at(target: pd.Series, predictions: pd.Series, threshold: float) -> float:
    """The share of the rows whose class is predicted right at the threshold: positive at or above it, other below."""
    return float(((predictions >= threshold) == (target == 1)).mean())


def _ece(target: pd.Series, predictions: pd.Series, uncalibrated: pd.Series) -> float:
    """The expected calibration error: the average, weighted by rows, of the absolute gap between a decile's mean
    prediction and its target rate.

    The deciles are those of ``uncalibrated``, the predictions before
    calibration (``deciles``), so they are the calibration table's deciles
    before and after calibration. A decile with no rows adds nothing.
    """
    by_decile = pd.DataFrame({"target": target, "prediction": predictions}).groupby(deciles(uncalibrated))
    gaps = (by_decile["prediction"].mean() - by_decile["target"].mean()).abs()
    return float((gaps * by_decile.size()).sum() / len(target))


def _target_rate_rises(target: pd.Series, uncalibrated: pd.Series) -> int:
    """How many deciles of ``uncalibrated`` (``deciles``) have a higher target rate than the decile before them.

    Deciles with no rows are skipped: a decile is compared with the nearest
    decile above it that has rows. 0 means the target rate never rises down
    the deciles.
    """
    target_rates = target.groupby(deciles(uncalibrated)).mean()
    return int((target_rates.diff() > 0).sum())


def _lift_top(target: pd.Series, predictions: pd.Series, share: float) -> float:
    """The lift of the top share of the rows; missing when it holds more rows than it asks for."""
    in_top = _in_top_share(predictions, share)
    if in_top.sum() > _asked_rows(share, len(predictions)):
        return math.nan
    return float(target[in_top].mean() / target.mean())


def _capture_rate_top(target: pd.Series, predictions: pd.Series, share: float) -> float:
    """The capture rate of the top share of the rows; missing when it holds more rows than it asks for."""
    in_top = _in_top_share(predictions, share)
    if in_top.sum() > _asked_rows(share, len(predictions)):
        return math.nan
    return int(target[in_top].sum()) / int(target.sum())


def metric_value(name: str, target: pd.Series, predictions: pd.Series) -> float:
    """Return one base metric of the predictions against the 0/1 target, such as ``auc``: missing unless the rows hold
    both classes.

    ``name`` is one of ``METRIC_DIRECTIONS``. Every base metric is worked
    out, and the one named is read; tuning scores each trial with it. A
    metric that raises raises here.
    """
    return _metric_values(target, predictions, [], [])[name]


def lift_table(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> pd.DataFrame:
    """Return the lift table: for each row set and decile, its rows, target rate, lift and lift interval, and the
    same counted down from decile 1, with the capture rate.

    ``row_sets``, ``target`` (0/1 integers) and ``predictions`` are matched
    by their index, as in ``metrics_table``. Each row set's rows are put in
    deciles of its predictions (``deciles``): decile 1 holds its highest
    predictions and decile 10 its lowest, and rows with the same prediction
    are always in the same decile, so the order of the rows changes
    nothing. A lift is a target rate over the row set's baseline, the
    target rate of all its rows: a lift of 2 means the rows hold twice the
    row set's share of positive rows.

    The columns, a row per decile that has rows, row sets in the order
    training, validation, test, deciles from 1:
    - ``row_set`` and ``decile``;
    - ``n``: the count of the decile's rows, and ``share``, that over the
      row set's rows, a tenth unless ties moved rows between deciles;
    - ``n_positive``: the count of its positive-class rows;
    - ``target_rate``: ``n_positive / n``;
    - ``lift``: the target rate over the row set's baseline;
    - ``lift_low`` and ``lift_high``: the lift interval, the ends of the 95%
      Wilson interval of the target rate (``wilson_interval``), each over
      the baseline;
    - ``cumulative_n``, ``cumulative_share``, ``cumulative_n_positive``,
      ``cumulative_target_rate`` and ``cumulative_lift``: the same of all
      the rows from decile 1 down to this one;
    - ``capture_rate``: ``cumulative_n_positive`` over the row set's
      positive rows, the share of them reached down to this decile.

    The last decile of a row set reaches all its rows, so its capture rate
    and its cumulative lift are 1. A row set with no positive rows has
    every lift, its interval and the capture rate missing, and raises
    nothing.
    """
    tables = []
    for row_set in ROW_SETS:
        table = _lift_of_row_set(_scored_rows(row_sets, target, predictions, row_set))
        table.insert(0, "row_set", row_set)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _lift_of_row_set(scored: pd.DataFrame) -> pd.DataFrame:
    """The lift table of one row set's scored rows (``_scored_rows``), without its row_set column."""
    table = scored.groupby("decile").agg(n=("target", "size"), n_positive=("target", "sum")).reset_index()
    n_rows, n_positive = len(scored), int(scored["target"].sum())
    table.insert(2, "share", table["n"] / n_rows)
    of_decile = _lift_columns(table["n"], table["n_positive"], n_rows, n_positive)
    table["target_rate"] = of_decile["target_rate"]
    table["lift"] = of_decile["lift"]
    table["lift_low"] = of_decile["lift_low"]
    table["lift_high"] = of_decile["lift_high"]
    table["cumulative_n"] = table["n"].cumsum()
    table["cumulative_share"] = table["cumulative_n"] / n_rows
    table["cumulative_n_positive"] = table["n_positive"].cumsum()
    down_to_decile = _lift_columns(table["cumulative_n"], table["cumulative_n_positive"], n_rows, n_positive)
    table["cumulative_target_rate"] = down_to_decile["target_rate"]
    table["cumulative_lift"] = down_to_decile["lift"]
    table["capture_rate"] = down_to_decile["capture_rate"]
    return table


def _lift_columns(n: pd.Series, n_positive: pd.Series, row_set_n: int, row_set_positive: int) -> pd.DataFrame:
    """The target rate, lift, lift interval and capture rate of groups of one row set's rows, each group of ``n`` rows
    and ``n_positive`` positive-class rows, of a row set of ``row_set_n`` rows and ``row_set_positive`` positive ones.

    The columns are ``target_rate``, ``lift``, ``lift_low`` and ``lift_high``
    (the ends of ``wilson_interval`` over the row set's baseline), and
    ``capture_rate``, ``n_positive`` over the row set's positive rows. A row
    set with no positive rows has every lift, its interval and the capture
    rate missing.
    """
    # Missing, not 0, when the row set has no positive rows, so that no lift or capture rate is divided by 0.
    baseline = row_set_positive / row_set_n if row_set_positive else math.nan
    target_rate = n_positive / n
    low, high = wilson_interval(n_positive, n)
    return pd.DataFrame(
        {
            "target_rate": target_rate,
            "lift": target_rate / baseline,
            "lift_low": low / baseline,
            "lift_high": high / baseline,
            "capture_rate": n_positive / (row_set_positive or math.nan),
        }
    )


def wilson_interval(n_positive: pd.Series, n: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return the low and high ends of the 95% Wilson interval of each target rate ``n_positive / n``.

    With k positive-class rows of n and z = 1.96, the ends are
    ``(k + z**2 / 2 -/+ z * sqrt(k * (n - k) / n + z**2 / 4)) / (n + z**2)``.
    It is worked out by that formula, with no random draws, and stays
    between 0 and 1 even when k is 0 or n, where the plain interval would
    not. A group of rows with no rows has both ends missing.
    """
    k, n = n_positive.astype("float64"), n.astype("float64")
    centre = k + WILSON_Z**2 / 2
    spread = WILSON_Z * np.sqrt(k * (n - k) / n + WILSON_Z**2 / 4)
    return (centre - spread) / (n + WILSON_Z**2), (centre + spread) / (n + WILSON_Z**2)


def top_shares_table(
    row_sets: pd.Series, target: pd.Series, predictions: pd.Series, top_shares: list[float]
) -> pd.DataFrame:
    """Return the top shares table: for each row set and top share, its rows, target rate, lift, lift interval,
    capture rate and mean prediction.

    ``row_sets``, ``target`` (0/1 integers) and ``predictions`` are matched
    by their index, as in ``lift_table``. A top share is the rows with the
    highest predictions, down to a share of the row set's rows, such as
    0.1 for the top 10% (an experiment's ``top_shares`` setting gives
    them). Of n rows, it asks for ``ceil(share * n)``
    rows, or 10 if that is more (or n, when n is below 10), and takes whole
    tied groups of predictions from the top while they fit, so it can hold
    fewer rows than it asks for. When that gives fewer than 10 rows (or n),
    it takes in whole tied groups until it has them, so it can hold more.
    The product is rounded before ``ceil``, so a floating-point error never
    adds a row. Rows with the same prediction are always all in or all out,
    so the order of the rows changes nothing.

    The target rate of a top share is what is elsewhere called precision
    @k, and its capture rate recall @k.

    The columns, a row per row set that has rows and top share, row sets in
    the order training, validation, test, top shares in the order given:
    - ``row_set``;
    - ``top_share``: the share asked for;
    - ``n``: the count of the rows it holds, and ``share``, that over the
      row set's rows: the share it actually holds;
    - ``n_positive``: the count of its positive-class rows;
    - ``target_rate``: ``n_positive / n``;
    - ``lift``: the target rate over the row set's baseline;
    - ``lift_low`` and ``lift_high``: the lift interval, the ends of the 95%
      Wilson interval of the target rate (``wilson_interval``), each over
      the baseline;
    - ``capture_rate``: ``n_positive`` over the row set's positive rows;
    - ``mean_prediction``: the mean of its predictions, to set beside the
      target rate.

    A row set with no positive rows has its lifts, their interval and the
    capture rate missing, and raises nothing.
    """
    tables = []
    for row_set in ROW_SETS:
        in_set = row_sets.index[row_sets == row_set]
        if not len(in_set):
            continue
        table = _top_shares_of_row_set(target.loc[in_set], predictions.loc[in_set], top_shares)
        table.insert(0, "row_set", row_set)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)[TOP_SHARES_COLUMNS]


def _top_shares_of_row_set(target: pd.Series, predictions: pd.Series, top_shares: list[float]) -> pd.DataFrame:
    """The top shares table of one row set's rows, without its row_set column."""
    in_tops = [_in_top_share(predictions, share) for share in top_shares]
    table = pd.DataFrame(
        {
            "top_share": pd.Series(top_shares, dtype="float64"),
            "n": pd.Series([int(in_top.sum()) for in_top in in_tops], dtype="int64"),
            "n_positive": pd.Series([int(target[in_top].sum()) for in_top in in_tops], dtype="int64"),
            "mean_prediction": pd.Series([predictions[in_top].mean() for in_top in in_tops], dtype="float64"),
        }
    )
    n_rows, n_positive = len(target), int(target.sum())
    table["share"] = table["n"] / n_rows
    return pd.concat([table, _lift_columns(table["n"], table["n_positive"], n_rows, n_positive)], axis="columns")


def confusion_matrix_table(
    row_sets: pd.Series, target: pd.Series, predictions: pd.Series, thresholds: list[float], top_shares: list[float]
) -> pd.DataFrame:
    """Return the confusion matrix table: for each row set and each threshold or top share, the true positives, false
    positives, false negatives and true negatives.

    ``row_sets``, ``target`` (0/1 integers) and ``predictions`` are matched
    by their index, as in ``lift_table``. A threshold or a top share picks
    the rows predicted positive, the leads that would be worked: at a
    threshold, the rows at or above it, as for precision and recall in
    ``metrics_table``; at a top share, the rows of that top share in
    ``top_shares_table``.

    The columns, a row per row set that has rows and threshold or top
    share, row sets in the order training, validation, test, then each of
    ``thresholds`` and then each of ``top_shares``, in the order given:
    - ``row_set``;
    - ``cut``: whether the row is of a threshold or a top share,
      ``threshold`` or ``top share``, and ``cut_value``, the threshold or
      the top share asked for;
    - ``n``: the count of the row set's rows, which the four counts add up to;
    - ``true_positives``: positive-class rows predicted positive;
    - ``false_positives``: other rows predicted positive;
    - ``false_negatives``: positive-class rows not predicted positive;
    - ``true_negatives``: other rows not predicted positive.
    """
    rows = []
    for row_set in ROW_SETS:
        in_set = row_sets.index[row_sets == row_set]
        if not len(in_set):
            continue
        set_target, set_predictions = target.loc[in_set], predictions.loc[in_set]
        cuts = [("threshold", threshold, set_predictions >= threshold) for threshold in thresholds]
        cuts += [("top share", share, _in_top_share(set_predictions, share)) for share in top_shares]
        for cut, cut_value, predicted_positive in cuts:
            counts = _confusion_counts(set_target, predicted_positive)
            rows.append({"row_set": row_set, "cut": cut, "cut_value": cut_value, "n": len(set_target)} | counts)
    return pd.DataFrame(rows, columns=CONFUSION_MATRIX_COLUMNS)


def _confusion_counts(target: pd.Series, predicted_positive: pd.Series) -> dict[str, int]:
    """The four counts of the confusion matrix of the 0/1 target against whether each row is predicted positive."""
    positive = target == 1
    return {
        "true_positives": int((positive & predicted_positive).sum()),
        "false_positives": int((~positive & predicted_positive).sum()),
        "false_negatives": int((positive & ~predicted_positive).sum()),
        "true_negatives": int((~positive & ~predicted_positive).sum()),
    }


def _in_top_share(predictions: pd.Series, share: float) -> pd.Series:
    """Whether each row is in the top share of the predictions, matched by the index, by the rule of
    ``top_shares_table``."""
    fewest = min(TOP_SHARE_FEWEST_ROWS, len(predictions))
    places = _places(predictions)
    in_top = places <= max(_asked_rows(share, len(predictions)), fewest)
    if in_top.sum() < fewest:
        # Take in whole tied groups: down to the first group's last place at or past the fewest rows.
        in_top = places <= places[places >= fewest].min()
    return in_top


def _asked_rows(share: float, n_rows: int) -> int:
    """The rows a top share asks for, ``ceil(share * n_rows)``, the product rounded first so that a floating-point
    error, such as 0.07 * 200 = 14.000000000000002, never adds a row."""
    return math.ceil(round(share * n_rows, 9))


def calibration_table(
    row_sets: pd.Series, target: pd.Series, predictions: pd.Series, calibrated: pd.Series | None = None
) -> pd.DataFrame:
    """Return the calibration table: for each row set, the mean prediction beside the target rate of each decile.

    The rows are matched and put in deciles as ``lift_table`` does: decile 1
    holds a row set's highest predictions. A model whose chances are the
    target rates seen has each decile's mean prediction near its target rate.

    ``calibrated``, when given, holds the calibrated predictions, matched by
    the index too: the table then gives every decile's mean prediction
    before calibration, then the same deciles' mean calibrated prediction.
    The deciles follow the predictions before calibration in both, so a
    decile holds the same rows and target rate before and after, and only
    its mean prediction moves.

    The columns, a row per decile that has rows, the rows before calibration
    first, then within each the row sets in the order training, validation,
    test, and the deciles from 1:
    - ``row_set``;
    - ``calibration``: ``before`` calibration or ``after`` it; only
      ``before`` when ``calibrated`` is not given;
    - ``decile``;
    - ``n``: the count of rows;
    - ``mean_prediction``: the mean of the decile's predictions;
    - ``target_rate``: the share of its rows of the positive class.
    """
    tables = []
    for calibration, chances in _before_and_after(predictions, calibrated):
        for row_set in ROW_SETS:
            scored = _scored_rows(row_sets, target, predictions, row_set)
            scored["prediction"] = chances.loc[scored.index]
            table = scored.groupby("decile").agg(
                n=("target", "size"), mean_prediction=("prediction", "mean"), target_rate=("target", "mean")
            )
            table = table.reset_index()
            table.insert(0, "row_set", row_set)
            table.insert(1, "calibration", calibration)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def importance_table(
    score_rows: Callable[[pd.DataFrame], pd.Series | np.ndarray], features: pd.DataFrame, target: pd.Series, seed: int
) -> pd.DataFrame:
    """Return the importance table: how far the AUC falls when each feature's values are shuffled.

    ``features`` holds the rows to score, the test rows in an experiment,
    with the features as the treatment steps receive them, ``target`` their
    class as 0/1 integers, matched by the index, and ``score_rows`` a
    function from such rows to each row's predicted chance of the positive
    class, in their order. Each feature in turn has its values shuffled
    among the rows ``IMPORTANCE_SHUFFLES`` times, the other features left as
    they were, and each fall is the AUC of the rows as given less the AUC of
    the shuffled rows. The shuffles are drawn from
    ``numpy.random.default_rng(seed)``, so the same rows and seed give the
    same table. Because only predictions are compared, the importance means
    the same for every algorithm.

    The columns, a row per feature, the largest mean fall first and ties in
    the order of the features:
    - ``feature``;
    - ``auc_drop``: the mean fall in AUC over the shuffles; near 0 for a
      feature the model does not use, and below 0 when shuffling happened
      to help;
    - ``auc_drop_std``: the standard deviation of the falls, their spread.
    """
    target = target.loc[features.index]
    auc = _auc(target, pd.Series(score_rows(features), index=features.index))
    rng = np.random.default_rng(seed)
    rows = []
    for name in features:
        drops = []
        for _ in range(IMPORTANCE_SHUFFLES):
            shuffled = features.copy()
            shuffled[name] = features[name].iloc[rng.permutation(len(features))].set_axis(features.index)
            drops.append(auc - _auc(target, pd.Series(score_rows(shuffled), index=features.index)))
        rows.append({"feature": name, "auc_drop": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False, kind="stable", ignore_index=True)


def _scored_rows(row_sets: pd.Series, target: pd.Series, predictions: pd.Series, row_set: str) -> pd.DataFrame:
    """The rows of one row set, the highest prediction first, with columns target, prediction and decile (``deciles``).

    Rows with the same prediction keep their order among themselves, which
    changes no number of the tables: they share a decile and a prediction.
    """
    in_set = row_sets.index[row_sets == row_set]
    scored = pd.DataFrame({"target": target.loc[in_set], "prediction": predictions.loc[in_set]})
    scored = scored.sort_values("prediction", ascending=False, kind="stable")
    scored["decile"] = deciles(scored["prediction"])
    return scored


def deciles(predictions: pd.Series) -> pd.Series:
    """Return each row's decile of the predictions, matched by the index: 1 holds the highest tenth, 10 the lowest.

    The rows are put in order of the prediction, the highest first. Rows
    with the same prediction, a tied group, all take the place of the
    group's last row, so a tied group is always in one decile. With that
    place p, of n rows, the decile is ``(p - 1) * 10 // n + 1``. With no
    tied predictions the deciles differ in size by at most one row; a tied
    group that would cross a decile's edge goes whole into the later decile,
    which can leave a decile with no rows. A row set of fewer than 10 rows
    leaves some deciles with none too. The order of the rows changes
    nothing.
    """
    return (_places(predictions) - 1) * 10 // len(predictions) + 1


def _places(predictions: pd.Series) -> pd.Series:
    """Each row's place in order of the prediction, 1 for the highest, a tied group all at the place of its last row."""
    return predictions.rank(method="max", ascending=False).astype("int64")


def _ks(target: pd.Series, predictions: pd.Series) -> float:
    """The KS statistic: the largest gap between the shares of the two classes' rows at or above a prediction.

    That is the largest gap between the true positive rate and the false
    positive rate of the ROC curve, every one of its points kept.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(target, predictions, drop_intermediate=False)
    return float(abs(true_positive_rate - false_positive_rate).max())
