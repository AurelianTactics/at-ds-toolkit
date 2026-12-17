"""Hand-built runs of a Snowflake experiment, as the Snowflake module reads them, for the comparison table.

Three tables, each with a row per run, matched by ``run_name``, as
snowflake-ml-python's ``list_params`` and ``list_metrics`` give them, and
as ``SHOW RUNS`` gives each run's status:

- the runs: each run's name and status, as Snowflake writes it;
- the settings: each run's resolved settings, flattened to dotted names and
  read back as text; a run that did not log a setting has it missing;
- the metrics: the metrics of the segment ``(all rows)`` of each row set,
  named by metric and row set; a failed run has every metric missing.

Four runs: the base (no hypothesis, as a base has none), two ablations, and
a failed run whose settings were logged but no metric. The base was logged
before the lift and capture rate at the top shares were metrics, so it has
them missing.

The test rows put the runs in another order than the validation rows, so a
table ordered by one cannot pass for the other:

- by ``auc_test``, best first: DROP_INCOME (0.80), BASE (0.79), FEWER_LEAVES
  (0.77), then TYPO with none; by ``auc_validation``: FEWER_LEAVES (0.81),
  BASE (0.80), DROP_INCOME (0.74);
- by ``log_loss_test``, lowest first: BASE (0.42), DROP_INCOME (0.45),
  FEWER_LEAVES (0.50), then TYPO; by ``log_loss_validation``: BASE (0.41),
  FEWER_LEAVES (0.44), DROP_INCOME (0.52);
- by ``lift_top_0.1_test``, best first: DROP_INCOME (2.9), FEWER_LEAVES
  (2.7), then BASE and TYPO with none, in the order given; by
  ``lift_top_0.1_validation``: FEWER_LEAVES (3.0), DROP_INCOME (2.6).
"""

import math

import pandas as pd

BASE = "BASE_20261215_090000"
DROP_INCOME = "DROP_INCOME_20261215_091000"
TYPO = "TYPO_20261215_092000"
FEWER_LEAVES = "FEWER_LEAVES_20261215_093000"

RUNS = pd.DataFrame(
    {
        "run_name": [BASE, DROP_INCOME, TYPO, FEWER_LEAVES],
        "status": ["FINISHED", "FINISHED", "FAILED", "FINISHED"],
    }
)

SETTINGS = pd.DataFrame(
    {
        "run_name": [BASE, DROP_INCOME, TYPO, FEWER_LEAVES],
        "algorithm": ["lightgbm", "lightgbm", "lightgbm", "lightgbm"],
        "hypothesis": [None, "Income adds nothing.", "A typo stops the run.", "Smaller trees overfit less."],
        "main_metric": ["auc", "auc", "auc", "auc"],
        "seed": ["7", "7", "7", "7"],
        "split.method": ["random", "random", "random", "random"],
    }
)

NAN = math.nan

# The columns in Snowflake's order: their names sorted.
METRICS = pd.DataFrame(
    {
        "run_name": [BASE, DROP_INCOME, TYPO, FEWER_LEAVES],
        "auc_test": [0.79, 0.80, NAN, 0.77],
        "auc_training": [0.95, 0.90, NAN, 0.88],
        "auc_validation": [0.80, 0.74, NAN, 0.81],
        "capture_rate_top_0.1_test": [NAN, 0.30, NAN, 0.28],
        "capture_rate_top_0.1_validation": [NAN, 0.27, NAN, 0.31],
        "lift_top_0.1_test": [NAN, 2.9, NAN, 2.7],
        "lift_top_0.1_validation": [NAN, 2.6, NAN, 3.0],
        "log_loss_test": [0.42, 0.45, NAN, 0.50],
        "log_loss_validation": [0.41, 0.52, NAN, 0.44],
    }
)
