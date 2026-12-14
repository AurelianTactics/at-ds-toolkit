"""Rows for the training pipeline's experiment stage: a small churn table whose target follows its two features.

A LightGBM model's numbers cannot be worked out by hand, so the tests check
what must be true of the record, and that the same rows and settings give
the same metrics.
"""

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
