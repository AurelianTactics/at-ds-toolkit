"""Hand-built settings for the training pipeline's tests: one whole experiment settings file.

``EXPERIMENT_YAML`` is the text of a settings file, and ``EXPERIMENT`` the
plain dict it reads as. Each test that changes a setting changes a deep copy
of ``EXPERIMENT``.
"""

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

# A logistic regression experiment: EXPERIMENT with the algorithm, its treatment steps and its hyperparameters changed.
LOGISTIC = EXPERIMENT | {
    "algorithm": "logistic",
    "treatment": ["impute", "scale", "one_hot"],
    "treatment_settings": {"one_hot": {"top_n": 2}},
    "hyperparameters": {"C": 0.5, "max_iter": 1000},
}
