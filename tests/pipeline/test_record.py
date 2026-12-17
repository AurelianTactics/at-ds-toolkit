"""What of a record is logged to a run of the project's Snowflake experiment, worked out with no connection.

The Snowflake module logs a record with these plain functions: the resolved
settings flattened to dotted names, a hash of the resolved settings, the
metrics of the segment ``(all rows)`` of each row set, and the run's name.
"""

import hashlib
from datetime import UTC, date, datetime

import pandas as pd

from at_ds_toolkit.pipeline.record import (
    all_rows_metrics,
    flatten_settings,
    logged_metric_name,
    run_name,
    settings_hash,
)


def test_flattening_names_a_setting_in_a_section_by_its_section_and_its_name():
    settings = {
        "seed": 7,
        "split": {"method": "random", "seed": 11},
        "treatment_settings": {"woe": {"n_buckets": 5}},
        "features": ["plan", "income"],
    }

    assert flatten_settings(settings) == {
        "seed": 7,
        "split.method": "random",
        "split.seed": 11,
        "treatment_settings.woe.n_buckets": 5,
        "features": ["plan", "income"],
    }


def test_flattening_keeps_an_empty_section_under_its_name():
    assert flatten_settings({"hyperparameters": {}, "seed": 7}) == {"hyperparameters": {}, "seed": 7}


# --- the hash of the resolved settings ---------------------------------------


def test_the_hash_is_the_sha256_of_the_settings_as_json_with_their_names_sorted():
    # Worked by hand: the settings as JSON, names sorted at every depth, are {"seed": 7, "split": {"a": 1, "seed": 11}}.
    expected = hashlib.sha256(b'{"seed": 7, "split": {"a": 1, "seed": 11}}').hexdigest()

    assert settings_hash({"split": {"seed": 11, "a": 1}, "seed": 7}) == expected


def test_the_hash_changes_with_any_value_and_not_with_the_order_of_the_settings():
    settings = {"seed": 7, "split": {"method": "random", "seed": 11}}

    assert settings_hash(settings) == settings_hash({"split": {"seed": 11, "method": "random"}, "seed": 7})
    assert settings_hash(settings) != settings_hash({"seed": 7, "split": {"method": "random", "seed": 12}})


def test_the_hash_takes_the_dates_of_a_split_by_dates_as_their_text():
    expected = hashlib.sha256(b'{"train": ["2023-01-01", "2023-06-30"]}').hexdigest()

    assert settings_hash({"train": [date(2023, 1, 1), date(2023, 6, 30)]}) == expected


# --- the run's name -----------------------------------------------------------

STARTED = datetime(2026, 12, 15, 15, 4, 27, tzinfo=UTC)


def test_a_run_is_named_by_its_settings_file_and_its_start_time():
    assert run_name("experiments/drop_income.yaml", STARTED) == "DROP_INCOME_20261215_150427"


def test_a_run_name_is_a_plain_snowflake_name_whatever_the_settings_file_is_called():
    # A plain Snowflake name holds only letters, digits and underscores, and starts with a letter or an underscore.
    assert run_name("experiments/fewer-leaves.v2.yaml", STARTED) == "FEWER_LEAVES_V2_20261215_150427"
    assert run_name("01_base.yaml", STARTED) == "_01_BASE_20261215_150427"


def test_running_an_experiment_again_a_second_later_gives_another_run_name():
    later = datetime(2026, 12, 15, 15, 4, 28, tzinfo=UTC)

    assert run_name("base.yaml", STARTED) != run_name("base.yaml", later)


# --- the metrics logged --------------------------------------------------------


def metrics_rows(rows: list[tuple]) -> pd.DataFrame:
    """A metrics table of the rows given, each (row set, segment, level, calibration, metric, value)."""
    columns = ["row_set", "segment", "level", "calibration", "metric", "value"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(n=100, n_positive=20)


def test_the_metrics_logged_are_those_of_all_the_rows_of_each_row_set_named_by_metric_and_row_set():
    metrics = metrics_rows(
        [
            ("training", "(all rows)", "(all rows)", "before", "auc", 0.9),
            ("training", "plan", "basic", "before", "auc", 0.7),
            ("validation", "(all rows)", "(all rows)", "before", "auc", 0.8),
            ("validation", "(all rows)", "(all rows)", "before", "precision_at_0.5", 0.6),
            ("test", "(all rows)", "(all rows)", "before", "auc", 0.75),
        ]
    )

    assert all_rows_metrics(metrics) == {
        "auc_training": 0.9,
        "auc_validation": 0.8,
        "precision_at_0.5_validation": 0.6,
        "auc_test": 0.75,
    }


def test_the_metrics_after_calibration_are_logged_beside_those_before_it():
    metrics = metrics_rows(
        [
            ("validation", "(all rows)", "(all rows)", "before", "brier_score", 0.2),
            ("validation", "(all rows)", "(all rows)", "after", "brier_score", 0.15),
        ]
    )

    assert all_rows_metrics(metrics) == {"brier_score_validation": 0.2, "brier_score_validation_calibrated": 0.15}


def test_a_logged_metric_is_named_by_metric_and_row_set_with_calibrated_after_calibration():
    assert logged_metric_name("auc", "validation") == "auc_validation"
    assert logged_metric_name("lift_top_0.1", "test") == "lift_top_0.1_test"
    assert logged_metric_name("brier_score", "validation", calibrated=True) == "brier_score_validation_calibrated"


def test_a_missing_metric_is_not_logged():
    metrics = metrics_rows(
        [
            ("test", "(all rows)", "(all rows)", "before", "auc", 0.75),
            ("test", "(all rows)", "(all rows)", "before", "precision_at_0.9", float("nan")),
        ]
    )

    assert all_rows_metrics(metrics) == {"auc_test": 0.75}
