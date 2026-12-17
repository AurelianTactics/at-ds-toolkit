"""Hand-built settings for the training pipeline's tests: one whole experiment settings file.

``EXPERIMENT_YAML`` is the text of a settings file, ``EXPERIMENT`` the
plain dict it reads as, and ``EXPERIMENT_RESOLVED`` its resolved settings,
every default filled. Each test that changes a setting changes a deep copy
of ``EXPERIMENT``. ``DATE_SPLIT`` is a split by dates with ranges that do not
overlap, and ``DATE_SPLIT_YAML`` its text in a settings file.
``UPPER_CASE_TABLES`` and ``NOT_UPPER_CASE_TABLES`` are table names the check
of every table name setting takes and refuses, and
``not_upper_case_table_message`` the line it gives for one it refuses.
"""

import re
from datetime import date

EXPERIMENT_YAML = """\
table: CHURN_FEATURES_V1
target: churned
key: customer_id
features: [tenure_months, contract_type]

seed: 7
split:
  method: random
  seed: 11
  test_rate: 0.2          # share of all rows
  validation_rate: 0.25   # share of the rows that are not test rows

algorithm: lightgbm
treatment: [categories]
# One thread and LightGBM's deterministic mode, so the same data and settings give the same model, printing nothing.
hyperparameters: {n_estimators: 20, learning_rate: 0.1, n_jobs: 1, deterministic: true, force_row_wise: true, verbose: -1}
main_metric: auc
"""

EXPERIMENT = {
    "table": "CHURN_FEATURES_V1",
    "target": "churned",
    "key": "customer_id",
    "features": ["tenure_months", "contract_type"],
    "seed": 7,
    "split": {"method": "random", "seed": 11, "test_rate": 0.2, "validation_rate": 0.25},
    "algorithm": "lightgbm",
    "treatment": ["categories"],
    "hyperparameters": {
        "n_estimators": 20,
        "learning_rate": 0.1,
        "n_jobs": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    },
    "main_metric": "auc",
}

# EXPERIMENT's resolved settings: EXPERIMENT with the default of each setting it leaves out that has one, written out
# by hand from the settings page (ADR 0007). Its random split hashes the key, and its one treatment step takes no
# setting, so its treatment_settings are empty.
EXPERIMENT_RESOLVED = EXPERIMENT | {
    "split": EXPERIMENT["split"] | {"by": "customer_id"},
    "thresholds": [],
    "top_shares": [0.01, 0.05, 0.1, 0.25],
    "segments": [],
    "min_segment_rows": 30,
    "calibrate": False,
    "treatment_settings": {},
}

# A split by dates: the training rows in the first half of 2023, the validation rows in July and the test rows in August.
DATE_SPLIT = {
    "method": "dates",
    "train": [date(2023, 1, 1), date(2023, 6, 30)],
    "validation": [date(2023, 7, 1), date(2023, 7, 31)],
    "test": [date(2023, 8, 1), date(2023, 8, 31)],
}

# DATE_SPLIT as a settings file writes it: PyYAML reads a day such as 2023-01-01 as a date.
DATE_SPLIT_YAML = """\
split:
  method: dates
  train: [2023-01-01, 2023-06-30]
  validation: [2023-07-01, 2023-07-31]
  test: [2023-08-01, 2023-08-31]
"""
# A logistic regression experiment: EXPERIMENT with the algorithm, its treatment steps and its hyperparameters changed.
LOGISTIC = EXPERIMENT | {
    "algorithm": "logistic",
    "treatment": ["impute", "scale", "one_hot"],
    "treatment_settings": {"one_hot": {"top_n": 2}},
    "hyperparameters": {"C": 0.5, "max_iter": 1000},
}

# A scorecard experiment: EXPERIMENT with logistic regression on the WoE of four buckets, 600 points at odds of 50 to 1
# and 20 points to double the odds.
SCORECARD_EXPERIMENT = EXPERIMENT | {
    "algorithm": "scorecard",
    "treatment": ["woe"],
    "treatment_settings": {"woe": {"n_buckets": 4}},
    "hyperparameters": {"C": 1.0},
    "scorecard": {"base_points": 600, "base_odds": 50, "points_to_double_odds": 20},
}

# Plain upper-case Snowflake table names, which every table name setting takes: one starting with a letter, one with
# digits, and one starting with an underscore.
UPPER_CASE_TABLES = ["CUSTOMER_CHURN", "CHURN_2026", "_STAGING"]

# Table names every table name setting refuses: all lower case, a lower-case letter, a space, a hyphen, a dot, and a
# leading digit.
NOT_UPPER_CASE_TABLES = [
    "customer_churn",
    "Customer_Churn",
    "CUSTOMER CHURN",
    "CUSTOMER-CHURN",
    "RAW.CUSTOMER_CHURN",
    "2026_CHURN",
]


def not_upper_case_table_message(setting: str, table: str) -> str:
    """The one line the check of a table name setting gives for a table that is not upper case, as a regex."""
    message = (
        f"Setting {setting!r} must be an upper-case Snowflake table name: capital letters, digits and underscores, "
        f"starting with a letter or an underscore, not {table!r}."
    )
    return "^" + re.escape(message) + "$"
