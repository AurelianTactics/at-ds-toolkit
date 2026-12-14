"""Evaluation: the long metrics table of an experiment's predictions on each row set."""

import math

import pandas as pd
from sklearn.metrics import log_loss

from ..eda.pandas_eda._helpers import ALL_ROWS, _auc
from .row_sets import ROW_SETS

# The metrics of the metrics table, in its order. The main_metric setting names one of them.
METRICS = ["auc", "log_loss"]

# Whether a higher value of each metric is better, which tuning needs to pick its best trial.
HIGHER_IS_BETTER = {"auc": True, "log_loss": False}


def metrics_table(row_sets: pd.Series, target: pd.Series, predictions: pd.Series) -> pd.DataFrame:
    """Return the long metrics table of the predictions: one row per row set, segment and metric.

    ``row_sets`` holds each row's row set, ``target`` its class as 0/1
    integers and ``predictions`` the predicted chance of the positive
    class; the three are matched by their index. The metrics are AUC and
    log loss, for the segment ``(all rows)`` of each row set. A metric of
    rows that do not hold both classes, or of no rows, is missing.

    The columns:
    - ``row_set``: ``training``, ``validation`` or ``test``, in that order;
    - ``segment`` and ``level``: the segment's column and level, both
      ``(all rows)`` for all the rows of the row set;
    - ``metric``: ``auc`` or ``log_loss``;
    - ``value``: the metric's value;
    - ``n`` and ``n_positive``: the count of rows and of positive-class rows.
    """
    target = target.loc[row_sets.index]
    predictions = predictions.loc[row_sets.index]
    rows = []
    for row_set in ROW_SETS:
        in_set = row_sets == row_set
        for metric in METRICS:
            rows.append(
                {
                    "row_set": row_set,
                    "segment": ALL_ROWS,
                    "level": ALL_ROWS,
                    "metric": metric,
                    "value": _metric(metric, target[in_set], predictions[in_set]),
                    "n": int(in_set.sum()),
                    "n_positive": int(target[in_set].sum()),
                }
            )
    return pd.DataFrame(rows)


def _metric(metric: str, target: pd.Series, predictions: pd.Series) -> float:
    """The metric of the predictions against the 0/1 target: missing unless the rows hold both classes."""
    if target.nunique() < 2:
        return math.nan
    if metric == "auc":
        return _auc(target, predictions)
    return float(log_loss(target, predictions))
