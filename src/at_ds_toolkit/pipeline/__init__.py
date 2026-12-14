"""Training pipeline: the stages that turn a table into a fitted, evaluated model and its record.

Pandas only (ADR 0001), and no module here but the Snowflake one imports
Snowflake (ADR 0005): the stage functions take resolved settings and
DataFrames, and write a record to a local folder. Uses the pandas EDA
package's rules for targets and levels, so every area agrees.
"""

from .evaluation import metrics_table
from .experiment import run_experiment
from .row_sets import assign_row_sets
from .settings import check_experiment_settings, read_settings
from .treatment import (
    apply_categories,
    apply_impute,
    apply_one_hot,
    apply_scale,
    learn_categories,
    learn_impute,
    learn_one_hot,
    learn_scale,
)

__all__ = [
    "apply_categories",
    "apply_impute",
    "apply_one_hot",
    "apply_scale",
    "assign_row_sets",
    "check_experiment_settings",
    "learn_categories",
    "learn_impute",
    "learn_one_hot",
    "learn_scale",
    "metrics_table",
    "read_settings",
    "run_experiment",
]
