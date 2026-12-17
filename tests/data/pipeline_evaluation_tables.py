"""Hand-built scored rows for the lift, calibration and importance tables, the deciles worked out by hand.

Decile 1 holds a row set's highest predictions and decile 10 its lowest.
A row set of n rows puts the row at place p (1 for the highest prediction)
in decile (p - 1) * 10 // n + 1, and rows with the same prediction all take
the place of the last of them.
"""

import pandas as pd

# The plots of every record, and the first bytes of every PNG file.
PLOT_FILES = [
    "roc.png",
    "precision_recall.png",
    "calibration_by_decile.png",
    "class_predictions.png",
    "lift_by_decile.png",
    "cumulative_gains.png",
    "importance.png",
]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The columns of the lift table, in its order.
LIFT_COLUMNS = [
    "row_set",
    "decile",
    "n",
    "share",
    "n_positive",
    "target_rate",
    "lift",
    "lift_low",
    "lift_high",
    "cumulative_n",
    "cumulative_share",
    "cumulative_n_positive",
    "cumulative_target_rate",
    "cumulative_lift",
    "capture_rate",
]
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
# The evaluation tables and plots that every record holds beside its metrics, in name order.
EVALUATION_FILES = sorted(
    [
        "lift_by_decile.csv",
        "top_shares.csv",
        "confusion_matrix.csv",
        "calibration_by_decile.csv",
        "importance.csv",
        *PLOT_FILES,
    ]
)
# LightGBM's built-in importance, which only a LightGBM experiment writes, and every evaluation file of its record.
LIGHTGBM_FILES = ["lightgbm_importance.csv", "lightgbm_importance.png"]
LIGHTGBM_EVALUATION_FILES = sorted(EVALUATION_FILES + LIGHTGBM_FILES)

# Training rows: 20 predictions from 1.00 down to 0.05, so each decile holds 2 rows. Of the 6 positive rows, two are
# in decile 1 (1.00, 0.95) and one each in deciles 2 (0.90), 3 (0.80), 4 (0.65) and 6 (0.45). Baseline 6 / 20 = 0.3.
TRAINING_PREDICTIONS = [round(1.0 - 0.05 * place, 2) for place in range(20)]
TRAINING_TARGET = [1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]

# Validation rows: 5 rows, at places 1 to 5, fall in deciles 1, 3, 5, 7 and 9; the other deciles have no rows.
# Baseline 2 / 5 = 0.4.
VALIDATION_PREDICTIONS = [0.9, 0.7, 0.5, 0.3, 0.1]
VALIDATION_TARGET = [1, 0, 1, 0, 0]

# Test rows: 10 rows that all have the same prediction, so all take place 10, the place of the last of them, and are in
# decile (10 - 1) * 10 // 10 + 1 = 10; deciles 1 to 9 have no rows. Two are positive. Baseline 2 / 10 = 0.2.
TEST_PREDICTIONS = [0.6] * 10
TEST_TARGET = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]

# The three row sets, in blocks.
SCORED_DECILES = {
    "row_set": ["training"] * 20 + ["validation"] * 5 + ["test"] * 10,
    "target": TRAINING_TARGET + VALIDATION_TARGET + TEST_TARGET,
    "prediction": TRAINING_PREDICTIONS + VALIDATION_PREDICTIONS + TEST_PREDICTIONS,
}

# The plan of each row of SCORED_DECILES, a segment: the rows take basic and plus in turn, the first row basic. Each row
# set holds both classes on each plan but the validation rows on plus, its second and fourth rows, which hold none of
# the positive class.
SCORED_PLANS = ["basic", "plus"] * 17 + ["basic"]

# Each decile's row set, decile, rows and positive rows.
DECILE_COUNTS = (
    [("training", decile, 2, n_positive) for decile, n_positive in zip(range(1, 11), [2, 1, 1, 1, 0, 1, 0, 0, 0, 0])]
    + [("validation", decile, 1, n_positive) for decile, n_positive in zip([1, 3, 5, 7, 9], [1, 0, 1, 0, 0])]
    + [("test", 10, 10, 2)]
)

# Each row set's baseline, the target rate of all its rows.
BASELINES = {"training": 0.3, "validation": 0.4, "test": 0.2}

# Each decile's mean prediction, in the order of DECILE_COUNTS. Training: the mean of each pair, (1.00 + 0.95) / 2 =
# 0.975 down to (0.10 + 0.05) / 2 = 0.075. Validation: each decile's one prediction. Test: 0.6 in its one decile.
MEAN_PREDICTIONS = [0.975 - 0.1 * place for place in range(10)] + VALIDATION_PREDICTIONS + [0.6]


def expected_lift_table() -> pd.DataFrame:
    """The lift table of SCORED_DECILES: each decile's target rate is n_positive / n, and its lift that over the baseline.

    For example training decile 1: 2 / 2 = 1.0, lift 1.0 / 0.3 = 3.33; validation decile 5: 1 / 1, lift 1 / 0.4 = 2.5.
    """
    table = pd.DataFrame(DECILE_COUNTS, columns=["row_set", "decile", "n", "n_positive"])
    table["target_rate"] = table["n_positive"] / table["n"]
    table["lift"] = [rate / BASELINES[row_set] for row_set, rate in zip(table["row_set"], table["target_rate"])]
    return table


def expected_calibration_table() -> pd.DataFrame:
    """The calibration table of SCORED_DECILES: each decile's rows, mean prediction and target rate (n_positive / n)."""
    counts = pd.DataFrame(DECILE_COUNTS, columns=["row_set", "decile", "n", "n_positive"])
    return pd.DataFrame(
        {
            "row_set": counts["row_set"],
            "calibration": "before",
            "decile": counts["decile"],
            "n": counts["n"],
            "mean_prediction": MEAN_PREDICTIONS,
            "target_rate": counts["n_positive"] / counts["n"],
        }
    )


# A calibration that gives every row of SCORED_DECILES the chance 0.5, as an isotonic step line with one step does.
FLAT_CALIBRATED = 0.5


def expected_flat_calibration_table() -> pd.DataFrame:
    """The calibration table of SCORED_DECILES with FLAT_CALIBRATED predictions after calibration.

    The rows before calibration come first, as in expected_calibration_table().
    The rows after hold the same deciles, which follow the predictions before
    calibration, so each has the same rows and target rate; only the mean
    prediction changes, to 0.5 in every decile.
    """
    before = expected_calibration_table()
    after = before.assign(calibration="after", mean_prediction=FLAT_CALIBRATED)
    return pd.concat([before, after], ignore_index=True)


def importance_rows() -> pd.DataFrame:
    """40 test rows with the target churned and three features, for a scoring that reads only signal.

    - ``signal``: 0 to 39, and churned is 1 from 20 on, so signal alone ranks the rows perfectly (AUC 1);
    - ``ignored``: values the scoring never reads, so shuffling them changes no prediction;
    - ``constant``: one value, so shuffling it changes nothing at all.
    """
    return pd.DataFrame(
        {
            "ignored": [(7 * row) % 40 for row in range(40)],
            "signal": list(range(40)),
            "constant": ["basic"] * 40,
            "churned": [0] * 20 + [1] * 20,
        }
    )


def score_by_signal(rows: pd.DataFrame) -> pd.Series:
    """A scoring that gives each row its signal over 40 as its chance of the positive class, and reads nothing else."""
    return rows["signal"] / 40
