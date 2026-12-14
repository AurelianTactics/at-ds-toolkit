"""Rows for the training pipeline's experiment stage: a small churn table whose target follows its two features.

A LightGBM model's numbers cannot be worked out by hand, so the tests check
what must be true of the record, and that the same rows and settings give
the same metrics.
"""

from datetime import date

import numpy as np
import pandas as pd


def experiment_rows() -> pd.DataFrame:
    """400 customers, one row each, keyed by customer_id, with the features of EXPERIMENT and the target churned.

    Customers on the monthly contract, and those with a short tenure, churn
    more often, so the model has something to find.
    """
    rng = np.random.default_rng(5)
    n_rows = 400
    contract_type = rng.choice(["monthly", "yearly", "two_year"], size=n_rows, p=[0.5, 0.3, 0.2])
    tenure_months = rng.integers(1, 73, size=n_rows)
    chance = 0.1 + 0.3 * (contract_type == "monthly") + 0.3 * (tenure_months < 12)
    return pd.DataFrame(
        {
            "customer_id": [f"C{number:05d}" for number in range(n_rows)],
            "contract_type": contract_type.astype(object),
            "tenure_months": tenure_months,
            "churned": (rng.random(n_rows) < chance).astype("int64"),
        }
    )


def dated_experiment_rows() -> pd.DataFrame:
    """experiment_rows() with a signup_date: one customer a day from 2023-01-01, the first five dates missing.

    With the ranges of DATED_EXPERIMENT_SPLIT the 400 rows fall, by hand:
    rows 0-4 have a missing date; rows 5-242 (2023-01-06 to 2023-08-31) are
    238 training rows; rows 243-303 (September and October) 61 validation
    rows; rows 304-364 (November and December) 61 test rows; and rows
    365-399 (2024-01-01 to 2024-02-04) are the 35 rows outside every range.
    """
    df = experiment_rows()
    df["signup_date"] = pd.date_range("2023-01-01", periods=len(df), freq="D")
    df.loc[:4, "signup_date"] = pd.NaT
    return df


# A split by dates of dated_experiment_rows(), each range including its first and last day.
DATED_EXPERIMENT_SPLIT = {
    "method": "dates",
    "train": [date(2023, 1, 1), date(2023, 8, 31)],
    "validation": [date(2023, 9, 1), date(2023, 10, 31)],
    "test": [date(2023, 11, 1), date(2023, 12, 31)],
}
