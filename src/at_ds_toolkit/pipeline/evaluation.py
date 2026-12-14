"""Evaluation: the long metrics table of an experiment's predictions on each row set."""

import math

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_curve

from ..eda.pandas_eda._helpers import ALL_ROWS, _auc, _column_levels
from .row_sets import ROW_SETS

# The metrics of the metrics table, in its order, before precision and recall at each threshold.
METRICS = ["auc", "gini", "ks", "log_loss", "brier_score", "average_precision", "baseline", "mean_prediction"]

# The values of the metrics table's calibration column: which predictions a row's metric is of.
BEFORE_CALIBRATION = "before"
AFTER_CALIBRATION = "after"

# The fewest rows a level of a segment needs for its metrics, unless the min_segment_rows setting gives another.
MIN_SEGMENT_ROWS = 30
# The level rules' numbers for a segment's levels: its most frequent values, or the buckets of a numeric column.
SEGMENT_TOP_N = 10
SEGMENT_BUCKETS = 10

# Whether a higher value of each metric that can score a trial is better, which tuning needs to pick its best trial.
# The baseline and the mean prediction are neither better high nor low, so they cannot tune.
HIGHER_IS_BETTER = {
    "auc": True,
    "gini": True,
    "ks": True,
    "log_loss": False,
    "brier_score": False,
    "average_precision": True,
}


def metric_names(thresholds: list[float]) -> list[str]:
    """Return the names of the metrics table's metrics, in its order, with precision and recall at each threshold.

    The names are those of ``METRICS``, then ``precision_at_<threshold>``
    and ``recall_at_<threshold>`` for each threshold, in the order given,
    such as ``precision_at_0.5``.
    """
    at_thresholds = [f"{metric}_at_{threshold}" for threshold in thresholds for metric in ["precision", "recall"]]
    return METRICS + at_thresholds


def metrics_table(
    row_sets: pd.Series,
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float] | None = None,
    segments: pd.DataFrame | None = None,
    min_rows: int = MIN_SEGMENT_ROWS,
    calibrated: pd.Series | None = None,
) -> pd.DataFrame:
    """Return the long metrics table of the predictions: one row per row set, segment, level, calibration and metric.

    ``row_sets`` holds each row's row set, ``target`` its class as 0/1
    integers and ``predictions`` the predicted chance of the positive
    class; the three are matched by their index. ``calibrated``, when
    given, holds the calibrated predictions, matched by the index too: the
    table then gives every metric of the predictions before calibration,
    then every metric of the calibrated ones, in the same order. The metrics are those of
    ``METRICS``, then precision and recall at each of ``thresholds``. A row
    is predicted to be of the positive class when its prediction is at or
    above the threshold.

    The metrics are worked out for all the rows of each row set, the
    segment ``(all rows)``, then for each level of each column of
    ``segments``, a DataFrame matched by its index. A column's levels follow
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
    thresholds = thresholds or []
    target = target.loc[row_sets.index]
    scored = {BEFORE_CALIBRATION: predictions.loc[row_sets.index]}
    if calibrated is not None:
        scored[AFTER_CALIBRATION] = calibrated.loc[row_sets.index]
    segment_levels = {}
    if segments is not None:
        segments = segments.loc[row_sets.index]
        segment_levels = {name: _column_levels(segments, name, SEGMENT_TOP_N, SEGMENT_BUCKETS) for name in segments}
    rows = []
    for calibration, scored_predictions in scored.items():
        rows += _rows_of_predictions(
            row_sets, target, scored_predictions, thresholds, segment_levels, min_rows, calibration
        )
    return pd.DataFrame(rows)


def _rows_of_predictions(
    row_sets: pd.Series,
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float],
    segment_levels: dict,
    min_rows: int,
    calibration: str,
) -> list[dict]:
    """The metrics table's rows of one set of predictions, before or after calibration: each row set, segment and level.

    ``segment_levels`` maps each segment's column to its rows' levels and
    the level order, as ``_column_levels`` gives them.
    """
    rows = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        values = _metric_values(target[in_set], predictions[in_set], thresholds)
        rows += _rows_of(row_set, ALL_ROWS, ALL_ROWS, calibration, values, target[in_set])
        for name, (places, order) in segment_levels.items():
            for place, level in enumerate(order):
                in_level = in_set & (places == place)
                values = _metric_values(target[in_level], predictions[in_level], thresholds)
                if in_level.sum() < min_rows:
                    values = dict.fromkeys(values, math.nan)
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


def _metric_values(target: pd.Series, predictions: pd.Series, thresholds: list[float]) -> dict[str, float]:
    """Each metric of the predictions against the 0/1 target, by name: all missing unless the rows hold both classes."""
    if target.nunique() < 2:
        return dict.fromkeys(metric_names(thresholds), math.nan)
    auc = _auc(target, predictions)
    values = {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": _ks(target, predictions),
        "log_loss": float(log_loss(target, predictions)),
        "brier_score": float(brier_score_loss(target, predictions)),
        "average_precision": float(average_precision_score(target, predictions)),
        "baseline": float(target.mean()),
        "mean_prediction": float(predictions.mean()),
    }
    for threshold in thresholds:
        predicted_positive = predictions >= threshold
        n_true_positive = int(target[predicted_positive].sum())
        n_predicted = int(predicted_positive.sum())
        values[f"precision_at_{threshold}"] = n_true_positive / n_predicted if n_predicted else math.nan
        values[f"recall_at_{threshold}"] = n_true_positive / int(target.sum())
    return values


def _metric(metric: str, target: pd.Series, predictions: pd.Series) -> float:
    """One metric of METRICS of the predictions against the 0/1 target: missing unless the rows hold both classes."""
    return _metric_values(target, predictions, [])[metric]


def _ks(target: pd.Series, predictions: pd.Series) -> float:
    """The KS statistic: the largest gap between the shares of the two classes' rows at or above a prediction.

    That is the largest gap between the true positive rate and the false
    positive rate of the ROC curve, every one of its points kept.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(target, predictions, drop_intermediate=False)
    return float(abs(true_positive_rate - false_positive_rate).max())
