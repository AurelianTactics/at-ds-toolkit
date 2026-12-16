"""Hand-built scored rows for the training pipeline's metrics table, with each metric worked out by hand."""

import math

import pandas as pd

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
METRIC_NAMES = ["auc", "gini", "ks", "log_loss", "brier_score", "average_precision", "baseline", "mean_prediction"]
# The metrics the default top shares add to an experiment's metrics table, after those above, in their order.
DEFAULT_TOP_SHARE_METRICS = [
    f"{metric}_top_{share}" for share in [0.01, 0.05, 0.1, 0.25] for metric in ["lift", "capture_rate"]
]

# Training rows: targets 0, 0, 1, 1 with predictions 0.1, 0.4, 0.35, 0.8.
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
}

# Validation rows: targets 0, 1, 1 with predictions 0.2, 0.9, 0.6. Both positive rows are above the other row.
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
}

# Precision and recall at the thresholds 0.35 and 0.5: a row at or above a threshold is predicted positive.
# Training: at 0.35, the rows 0.4, 0.35 and 0.8 are predicted positive, 2 of them positive (precision 2 / 3), and both
# positive rows are among them (recall 1). At 0.5, only 0.8 is: precision 1 / 1, recall 1 / 2.
TRAINING_AT_THRESHOLDS = {
    "precision_at_0.35": 2 / 3,
    "recall_at_0.35": 1.0,
    "precision_at_0.5": 1.0,
    "recall_at_0.5": 0.5,
}
# Validation: at both, the rows 0.9 and 0.6 are predicted positive, both positive: precision 1 and recall 1.
VALIDATION_AT_THRESHOLDS = {
    "precision_at_0.35": 1.0,
    "recall_at_0.35": 1.0,
    "precision_at_0.5": 1.0,
    "recall_at_0.5": 1.0,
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
