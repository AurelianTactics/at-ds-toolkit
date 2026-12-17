"""Hand-built scored rows for the training pipeline's metrics table, with each metric worked out by hand."""

import math

import pandas as pd

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.settings import EXPERIMENT_DEFAULTS

# Each row's row set, target, prediction and plan, the row sets mixed. Plan is a segment's column.
SCORED = {
    "row_set": [
        "training",
        "validation",
        "training",
        "test",
        "training",
        "validation",
        "training",
        "test",
        "validation",
    ],
    "target": [0, 0, 0, 0, 1, 1, 1, 0, 1],
    "prediction": [0.1, 0.2, 0.4, 0.3, 0.35, 0.9, 0.8, 0.5, 0.6],
    "plan": ["basic", "basic", "pro", "basic", "basic", "pro", "pro", "pro", None],
}

# The metrics of the metrics table, in its order, with no thresholds named.
METRIC_NAMES = [
    "auc",
    "gini",
    "ks",
    "log_loss",
    "brier_score",
    "average_precision",
    "baseline",
    "mean_prediction",
    "accuracy_always_no",
    "ece",
    "target_rate_rises",
]
# The metrics the default top shares add to an experiment's metrics table, after those above, in their order.
DEFAULT_TOP_SHARE_METRICS = [
    f"{metric}_top_{share}" for share in [0.01, 0.05, 0.1, 0.25] for metric in ["lift", "capture_rate"]
]

# Training rows: targets 0, 0, 1, 1 with predictions 0.1, 0.4, 0.35, 0.8. Highest first, the 4 rows are at places 1 to
# 4, so in deciles (p - 1) * 10 // 4 + 1: 0.8 in decile 1, 0.4 in 3, 0.35 in 6 and 0.1 in 8, one row each.
TRAINING = {
    # Of the 4 (positive, other) pairs, the positive row is higher in 3 (0.35 < 0.4 is the one miss): 3 / 4.
    "auc": 0.75,
    # 2 * AUC - 1.
    "gini": 0.5,
    # The largest gap between the shares of the two classes' rows at or below a prediction: at 0.1 the other
    # class has 1 / 2 of its rows and the positive class none, and at 0.4 the other class 2 / 2 and the positive 1 / 2.
    "ks": 0.5,
    # The mean of -ln(chance given to the row's class): -(ln 0.9 + ln 0.6 + ln 0.35 + ln 0.8) / 4 = 0.4723.
    "log_loss": -(math.log(0.9) + math.log(0.6) + math.log(0.35) + math.log(0.8)) / 4,
    # The mean of (prediction - target) ** 2: (0.01 + 0.16 + 0.4225 + 0.04) / 4.
    "brier_score": 0.158125,
    # From the highest prediction down: 0.8 is positive (precision 1, recall 1 / 2), 0.4 is not, 0.35 is positive
    # (precision 2 / 3, recall 1). Each rise in recall times the precision there: 1 / 2 * 1 + 1 / 2 * 2 / 3.
    "average_precision": 0.5 + 1 / 3,
    # 2 positive rows of 4.
    "baseline": 0.5,
    # (0.1 + 0.4 + 0.35 + 0.8) / 4.
    "mean_prediction": 0.4125,
    # 1 - the baseline: 2 rows of the other class of 4.
    "accuracy_always_no": 0.5,
    # One row a decile, so each gap is |prediction - target|: (0.2 + 0.4 + 0.65 + 0.1) / 4.
    "ece": 0.3375,
    # The target rates down the deciles: 1, 0, 1, 0. Only decile 6 is higher than the one before it.
    "target_rate_rises": 1,
}

# Validation rows: targets 0, 1, 1 with predictions 0.2, 0.9, 0.6. Both positive rows are above the other row.
# Highest first, in deciles (p - 1) * 10 // 3 + 1: 0.9 in decile 1, 0.6 in 4 and 0.2 in 7, one row each.
VALIDATION = {
    "auc": 1.0,
    "gini": 1.0,
    # At 0.2 every row of the other class and none of the positive class.
    "ks": 1.0,
    # -(ln 0.8 + ln 0.9 + ln 0.6) / 3 = 0.2798.
    "log_loss": -(math.log(0.8) + math.log(0.9) + math.log(0.6)) / 3,
    # (0.04 + 0.01 + 0.16) / 3.
    "brier_score": 0.07,
    # Both positive rows come first, each at precision 1.
    "average_precision": 1.0,
    "baseline": 2 / 3,
    # (0.2 + 0.9 + 0.6) / 3.
    "mean_prediction": 1.7 / 3,
    "accuracy_always_no": 1 / 3,
    # (0.1 + 0.4 + 0.2) / 3.
    "ece": 0.7 / 3,
    # The target rates down the deciles: 1, 1, 0. They never rise.
    "target_rate_rises": 0,
}

# Test rows: two rows of the other class only, so no metric can be worked out: every one is missing.

# The validation rows calibrated to 0.5 each: the classes are tied in every pair, and every row is given an even chance.
VALIDATION_CALIBRATED_TO_HALF = {
    # Each of the 2 (positive, other) pairs is a tie, counting half.
    "auc": 0.5,
    "gini": 0.0,
    # Every row at the one prediction: the shares of both classes rise together.
    "ks": 0.0,
    # -ln 0.5 for every row.
    "log_loss": math.log(2),
    # (0.5 - target) ** 2 = 0.25 for every row.
    "brier_score": 0.25,
    # One step from recall 0 to 1 at precision 2 / 3.
    "average_precision": 2 / 3,
    "baseline": 2 / 3,
    "mean_prediction": 0.5,
    "accuracy_always_no": 1 / 3,
    # The deciles are those of the predictions before calibration, 1, 4 and 7, one row each, so each gap is
    # |0.5 - target|. Had the deciles followed the calibrated predictions, all three rows, tied at 0.5, would be one
    # decile, and the ECE |0.5 - 2 / 3| = 1 / 6.
    "ece": 0.5,
    # The same deciles, so the same target rates as before calibration: 1, 1, 0.
    "target_rate_rises": 0,
}

# Precision, recall, F1 and accuracy at the thresholds 0.35 and 0.5: a row at or above a threshold is predicted positive.
# Training: at 0.35, the rows 0.4, 0.35 and 0.8 are predicted positive, 2 of them positive (precision 2 / 3), and both
# positive rows are among them (recall 1): 2 true positives, 1 false positive, no false negative, 1 true negative, so
# F1 = 2 * 2 / (2 * 2 + 1 + 0) and 3 of the 4 rows are right. At 0.5, only 0.8 is: precision 1 / 1, recall 1 / 2,
# 1 true positive, no false positive, 1 false negative and 2 true negatives, so F1 = 2 / (2 + 0 + 1) and 3 of 4 right.
TRAINING_AT_THRESHOLDS = {
    "precision_at_0.35": 2 / 3,
    "recall_at_0.35": 1.0,
    "f1_at_0.35": 0.8,
    "accuracy_at_0.35": 0.75,
    "precision_at_0.5": 1.0,
    "recall_at_0.5": 0.5,
    "f1_at_0.5": 2 / 3,
    "accuracy_at_0.5": 0.75,
}
# Validation: at both, the rows 0.9 and 0.6 are predicted positive, both positive, and the row 0.2 is not: every row is
# right, so precision, recall, F1 and accuracy are 1.
VALIDATION_AT_THRESHOLDS = {
    "precision_at_0.35": 1.0,
    "recall_at_0.35": 1.0,
    "f1_at_0.35": 1.0,
    "accuracy_at_0.35": 1.0,
    "precision_at_0.5": 1.0,
    "recall_at_0.5": 1.0,
    "f1_at_0.5": 1.0,
    "accuracy_at_0.5": 1.0,
}

# The plan segment's levels, learned from all 9 rows: basic and pro have 4 rows each (the tie goes to the one that
# sorts first), then (missing) for the one row with no plan. Training: basic holds the rows 0.1 (other class) and
# 0.35 (positive), pro the rows 0.4 (other class) and 0.8 (positive), (missing) none. Each level of the validation and
# test rows holds one row or none.
TRAINING_BASIC = {
    "auc": 1.0,
    "gini": 1.0,
    "ks": 1.0,
    "log_loss": -(math.log(0.9) + math.log(0.35)) / 2,
    # (0.01 + 0.4225) / 2.
    "brier_score": 0.21625,
    "average_precision": 1.0,
    "baseline": 0.5,
    "mean_prediction": 0.225,
    "accuracy_always_no": 0.5,
    # The level's own deciles: 0.35 in decile 1 and 0.1 in decile 6, so (0.65 + 0.1) / 2.
    "ece": 0.375,
    # Target rates 1, then 0.
    "target_rate_rises": 0,
}
TRAINING_PRO = {
    "auc": 1.0,
    "gini": 1.0,
    "ks": 1.0,
    "log_loss": -(math.log(0.6) + math.log(0.8)) / 2,
    # (0.16 + 0.04) / 2.
    "brier_score": 0.1,
    "average_precision": 1.0,
    "baseline": 0.5,
    "mean_prediction": 0.6,
    "accuracy_always_no": 0.5,
    # 0.8 in decile 1 and 0.4 in decile 6, so (0.2 + 0.4) / 2.
    "ece": 0.3,
    # Target rates 1, then 0.
    "target_rate_rises": 0,
}
# Each (row set, level) of the plan segment with its row count and count of the positive class.
PLAN_COUNTS = [
    ("training", "basic", 2, 1),
    ("training", "pro", 2, 1),
    ("training", "(missing)", 0, 0),
    ("validation", "basic", 1, 0),
    ("validation", "pro", 1, 1),
    ("validation", "(missing)", 1, 1),
    ("test", "basic", 1, 0),
    ("test", "pro", 1, 0),
    ("test", "(missing)", 0, 0),
]


# Ten test rows whose ties leave deciles empty, for the metrics worked out from deciles and at thresholds. Highest first:
# the three rows at 0.9 take place 3, so all are in decile 3 and deciles 1 and 2 are empty; 0.6 is decile 4; the two
# rows at 0.5 take place 6, so decile 5 is empty; then 0.4, 0.3, 0.2 and 0.1 are deciles 7 to 10.
TIED = {
    "row_set": ["test"] * 10,
    "target": [1, 1, 0, 1, 0, 0, 0, 1, 0, 0],
    "prediction": [0.9, 0.9, 0.9, 0.6, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1],
}
# Each decile with rows: its rows, mean prediction, target rate, and the gap between the two.
#   decile 3:  3 rows, 0.9, 2 / 3, gap 0.9 - 2 / 3      decile 7:  1 row, 0.4, 0, gap 0.4
#   decile 4:  1 row,  0.6, 1,     gap 0.4              decile 8:  1 row, 0.3, 1, gap 0.7
#   decile 6:  2 rows, 0.5, 0,     gap 0.5              decile 9:  1 row, 0.2, 0, gap 0.2
#                                                       decile 10: 1 row, 0.1, 0, gap 0.1
TIED_METRICS = {
    # 4 positive rows of 10, so always predicting the other class is right for 6.
    "accuracy_always_no": 0.6,
    # The gaps weighted by rows: (3 * (0.9 - 2 / 3) + 0.4 + 2 * 0.5 + 0.4 + 0.7 + 0.2 + 0.1) / 10 = (0.7 + 2.8) / 10.
    "ece": 0.35,
    # The target rates down the deciles with rows: 2 / 3, 1, 0, 0, 1, 0, 0. They rise at decile 4 and at decile 8; the
    # empty deciles 1, 2 and 5 are skipped, so decile 3 and decile 6 are not counted as rises from nothing.
    "target_rate_rises": 2,
}
# At 0.5, the six rows at or above it are predicted positive: 3 true positives (two at 0.9, one at 0.6), 3 false
# positives (one at 0.9, both at 0.5), 1 false negative (0.3) and 3 true negatives. F1 = 2 * 3 / (2 * 3 + 3 + 1).
# At 0.55, the four rows at 0.9 and 0.6: 3 true positives, 1 false positive, 1 false negative, 5 true negatives.
# At 0.95, no row: no true positive, so F1 is 0, and the 6 rows of the other class are right.
TIED_AT_THRESHOLDS = {
    "f1_at_0.5": 0.6,
    "accuracy_at_0.5": 0.6,
    "f1_at_0.55": 0.75,
    "accuracy_at_0.55": 0.8,
    "f1_at_0.95": 0.0,
    "accuracy_at_0.95": 0.6,
}


def metrics_table(
    row_sets: pd.Series,
    target: pd.Series,
    predictions: pd.Series,
    thresholds: list[float] | None = None,
    segments: pd.DataFrame | None = None,
    min_rows: int | None = None,
    calibrated: pd.Series | None = None,
    top_shares: list[float] | None = None,
) -> pd.DataFrame:
    """``pipeline.metrics_table``, which takes every setting it reads, with the experiment's default thresholds and
    fewest rows of a segment's level, from ``EXPERIMENT_DEFAULTS``, no segments and no top shares, unless given: the
    table most of these tests need.

    No top shares, unlike the experiment's default, keeps the expected tables
    of these tests short; the tests of the top shares give them.
    """
    if thresholds is None:
        thresholds = EXPERIMENT_DEFAULTS["thresholds"]
    if min_rows is None:
        min_rows = EXPERIMENT_DEFAULTS["min_segment_rows"]
    if top_shares is None:
        top_shares = []
    return pipeline.metrics_table(row_sets, target, predictions, thresholds, top_shares, segments, min_rows, calibrated)


def metric_rows(
    row_set: str, segment: str, level: str, values: dict, n: int, n_positive: int, calibration: str = "before"
) -> pd.DataFrame:
    """The rows of the long metrics table for one row set and one level of a segment, from a dict of metric values.

    ``calibration`` says which predictions were scored: ``before`` calibration or ``after`` it.
    """
    return pd.DataFrame(
        {
            "row_set": row_set,
            "segment": segment,
            "level": level,
            "calibration": calibration,
            "metric": list(values),
            "value": list(values.values()),
            "n": n,
            "n_positive": n_positive,
        }
    )


def expected_metrics(calibration: str = "before") -> pd.DataFrame:
    """The long metrics table of SCORED, with no segments and no thresholds, worked out by hand above.

    ``calibration`` fills the column that says which predictions were scored.
    """
    missing = dict.fromkeys(METRIC_NAMES, math.nan)
    return pd.concat(
        [
            metric_rows("training", "(all rows)", "(all rows)", TRAINING, 4, 2, calibration),
            metric_rows("validation", "(all rows)", "(all rows)", VALIDATION, 3, 2, calibration),
            metric_rows("test", "(all rows)", "(all rows)", missing, 2, 0, calibration),
        ],
        ignore_index=True,
    )
