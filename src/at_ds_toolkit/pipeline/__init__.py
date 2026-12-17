"""Training pipeline: the stages that turn a table into a fitted, evaluated model and its record.

Pandas only (ADR 0001), and no module here but the Snowflake one imports
Snowflake (ADR 0005): the stage functions take resolved settings and
DataFrames, and write a record to a local folder. Uses the pandas EDA
package's rules for targets and levels, so every area agrees.
"""

from .batch import run_batch
from .calibration import base_model, calibrate_model
from .comparison import comparison_table
from .evaluation import (
    calibration_table,
    confusion_matrix_table,
    importance_table,
    key_metrics_table,
    lift_table,
    metrics_table,
    top_shares_table,
)
from .experiment import run_experiment
from .features import run_features
from .lightgbm_model import lightgbm_importance_table
from .pull import run_pull
from .row_sets import assign_row_sets
from .settings import (
    check_experiment_settings,
    check_features_settings,
    check_project_settings,
    check_pull_settings,
    check_register_settings,
    fill_experiment_defaults,
    read_settings,
    resolve_experiment_settings,
)
from .treatment import (
    apply_categories,
    apply_impute,
    apply_one_hot,
    apply_scale,
    apply_woe,
    learn_categories,
    learn_impute,
    learn_one_hot,
    learn_scale,
    learn_woe,
)
from .tuning import random_search

__all__ = [
    "apply_categories",
    "apply_impute",
    "apply_one_hot",
    "apply_scale",
    "apply_woe",
    "assign_row_sets",
    "base_model",
    "calibrate_model",
    "calibration_table",
    "check_experiment_settings",
    "check_features_settings",
    "check_project_settings",
    "check_pull_settings",
    "check_register_settings",
    "comparison_table",
    "confusion_matrix_table",
    "fill_experiment_defaults",
    "importance_table",
    "key_metrics_table",
    "learn_categories",
    "learn_impute",
    "learn_one_hot",
    "learn_scale",
    "learn_woe",
    "lift_table",
    "lightgbm_importance_table",
    "metrics_table",
    "random_search",
    "read_settings",
    "resolve_experiment_settings",
    "run_batch",
    "run_experiment",
    "run_features",
    "run_pull",
    "top_shares_table",
]
