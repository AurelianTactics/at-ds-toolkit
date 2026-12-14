"""Hand-built scored rows for the training pipeline's metrics table, with each metric worked out by hand."""

import math

import pandas as pd

# Each row's row set, target and prediction, the row sets mixed.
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
}

# Training rows: targets 0, 0, 1, 1 with predictions 0.1, 0.4, 0.35, 0.8.
# AUC: of the 4 (positive, other) pairs, the positive row is higher in 3 (0.35 < 0.4 is the one miss): 3 / 4.
TRAINING_AUC = 0.75
# Log loss: the mean of -ln(chance given to the row's class): -(ln 0.9 + ln 0.6 + ln 0.35 + ln 0.8) / 4 = 0.4723.
TRAINING_LOG_LOSS = -(math.log(0.9) + math.log(0.6) + math.log(0.35) + math.log(0.8)) / 4

# Validation rows: targets 0, 1, 1 with predictions 0.2, 0.9, 0.6. Both positive rows are above the other row.
VALIDATION_AUC = 1.0
# -(ln 0.8 + ln 0.9 + ln 0.6) / 3 = 0.2798.
VALIDATION_LOG_LOSS = -(math.log(0.8) + math.log(0.9) + math.log(0.6)) / 3

# Test rows: two rows of the other class only, so no metric can be worked out: both are missing.


def expected_metrics() -> pd.DataFrame:
    """The long metrics table of SCORED, worked out by hand above."""
    return pd.DataFrame(
        {
            "row_set": ["training", "training", "validation", "validation", "test", "test"],
            "segment": ["(all rows)"] * 6,
            "level": ["(all rows)"] * 6,
            "metric": ["auc", "log_loss"] * 3,
            "value": [TRAINING_AUC, TRAINING_LOG_LOSS, VALIDATION_AUC, VALIDATION_LOG_LOSS, math.nan, math.nan],
            "n": [4, 4, 3, 3, 2, 2],
            "n_positive": [2, 2, 2, 2, 0, 0],
        }
    )
