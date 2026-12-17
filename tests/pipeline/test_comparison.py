"""The comparison table: one row per run of a project's Snowflake experiment, built from hand-built runs.

The Snowflake module reads the runs, their settings and their metrics; the
plain function tested here builds the table from them, with no connection.
The Snowflake module's reading is run once, against stand-ins for the
session and the tracking.
"""

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation, snowflake

from data.pipeline_comparison import BASE, DROP_INCOME, FEWER_LEAVES, METRICS, NAN, RUNS, SETTINGS, TYPO
from data.pipeline_snowflake import StandInSession, StandInTracking


def test_the_table_has_one_row_per_run_with_its_name_hypothesis_algorithm_and_status():
    table = pipeline.comparison_table(RUNS, SETTINGS, METRICS).set_index("run_name")

    assert sorted(table.index) == sorted([BASE, DROP_INCOME, TYPO, FEWER_LEAVES])
    assert table.loc[DROP_INCOME, "hypothesis"] == "Income adds nothing."
    assert table.loc[DROP_INCOME, "algorithm"] == "lightgbm"
    assert table.loc[DROP_INCOME, "status"] == "finished"
    assert table.loc[TYPO, "status"] == "failed"
    assert table.loc[BASE, "hypothesis"] is None


def test_each_row_has_the_all_rows_metrics_of_each_row_set_and_a_failed_run_has_them_missing():
    table = pipeline.comparison_table(RUNS, SETTINGS, METRICS).set_index("run_name")

    assert table.loc[DROP_INCOME, ["auc_training", "auc_validation", "auc_test"]].tolist() == [0.90, 0.74, 0.80]
    assert table.loc[DROP_INCOME, "log_loss_validation"] == 0.52
    assert table.loc[TYPO, ["auc_training", "auc_validation", "auc_test", "log_loss_validation"]].isna().all()


def test_a_run_logged_before_the_top_share_metrics_has_them_missing():
    table = pipeline.comparison_table(RUNS, SETTINGS, METRICS).set_index("run_name")

    assert table.loc[BASE, ["lift_top_0.1_test", "capture_rate_top_0.1_test"]].isna().all()
    assert table.loc[BASE, "auc_test"] == 0.79


# --- the order of the columns -------------------------------------------------


def test_after_status_come_the_main_metric_lift_and_capture_rate_at_the_top_10_percent_test_first_then_the_rest():
    table = pipeline.comparison_table(RUNS, SETTINGS, METRICS)

    assert table.columns.tolist() == [
        "run_name",
        "hypothesis",
        "algorithm",
        "status",
        "auc_test",
        "auc_validation",
        "lift_top_0.1_test",
        "lift_top_0.1_validation",
        "capture_rate_top_0.1_test",
        "capture_rate_top_0.1_validation",
        "auc_training",
        "log_loss_test",
        "log_loss_validation",
    ]


def test_a_main_metric_that_is_the_lift_at_the_top_10_percent_has_its_columns_once():
    settings = SETTINGS.assign(main_metric="lift_top_0.1")

    table = pipeline.comparison_table(RUNS, settings, METRICS)

    assert table.columns.tolist() == [
        "run_name",
        "hypothesis",
        "algorithm",
        "status",
        "lift_top_0.1_test",
        "lift_top_0.1_validation",
        "capture_rate_top_0.1_test",
        "capture_rate_top_0.1_validation",
        "auc_test",
        "auc_training",
        "auc_validation",
        "log_loss_test",
        "log_loss_validation",
    ]
    # Best first by the test rows, then the run logged before the top share metrics, and the failed run.
    assert table["run_name"].tolist() == [DROP_INCOME, FEWER_LEAVES, BASE, TYPO]


def test_a_column_that_no_run_logged_is_left_out():
    # Every run was logged before the top share metrics, so none has them.
    metrics = METRICS.drop(columns=[column for column in METRICS if "_top_" in column])

    table = pipeline.comparison_table(RUNS, SETTINGS, metrics)

    assert table.columns.tolist() == [
        "run_name",
        "hypothesis",
        "algorithm",
        "status",
        "auc_test",
        "auc_validation",
        "auc_training",
        "log_loss_test",
        "log_loss_validation",
    ]


# --- the order of the rows ----------------------------------------------------


def test_the_rows_are_ordered_by_the_main_metric_on_the_test_rows_best_first_with_missing_ones_last():
    # The runs' main_metric is auc. On the test rows: 0.80, 0.79, 0.77, then the failed run with none. The validation
    # rows would give another order: FEWER_LEAVES, BASE, DROP_INCOME.
    table = pipeline.comparison_table(RUNS, SETTINGS, METRICS)

    assert table["run_name"].tolist() == [DROP_INCOME, BASE, FEWER_LEAVES, TYPO]
    assert table.index.tolist() == [0, 1, 2, 3]


def test_a_main_metric_that_is_better_low_orders_the_rows_lowest_first():
    # log_loss_test: 0.42, 0.45, 0.50, then the failed run with none.
    settings = SETTINGS.assign(main_metric="log_loss")

    table = pipeline.comparison_table(RUNS, settings, METRICS)

    assert table["run_name"].tolist() == [BASE, DROP_INCOME, FEWER_LEAVES, TYPO]


@pytest.mark.parametrize(
    ("main_metric", "values", "expected"),
    [
        # ECE: 0.02, 0.03, 0.05, then the failed run with none.
        ("ece", [0.02, 0.05, NAN, 0.03], [BASE, FEWER_LEAVES, DROP_INCOME, TYPO]),
        # Target rate rises: 0, 1, 2, then the failed run with none.
        ("target_rate_rises", [1, 0, NAN, 2], [DROP_INCOME, BASE, FEWER_LEAVES, TYPO]),
    ],
)
def test_a_main_metric_of_ece_or_target_rate_rises_orders_the_rows_lowest_first(main_metric, values, expected):
    # The same values on the validation and the test rows, so the order holds whichever row set orders the table.
    metrics = METRICS.assign(**{f"{main_metric}_test": values, f"{main_metric}_validation": values})
    settings = SETTINGS.assign(main_metric=main_metric)

    table = pipeline.comparison_table(RUNS, settings, metrics)

    assert table["run_name"].tolist() == expected


@pytest.mark.parametrize("main_metric", evaluation.metric_names([0.5], [0.1]))
def test_each_metric_orders_the_rows_lowest_first_only_when_it_is_a_loss_an_error_or_a_count_of_rises(main_metric):
    # Test values 0.2, 0.3, 0.1, then the failed run with none.
    metrics = METRICS.assign(**{f"{main_metric}_test": [0.2, 0.3, NAN, 0.1]})
    settings = SETTINGS.assign(main_metric=main_metric)

    table = pipeline.comparison_table(RUNS, settings, metrics)

    if main_metric in ["log_loss", "brier_score", "ece", "target_rate_rises"]:
        assert table["run_name"].tolist() == [FEWER_LEAVES, BASE, DROP_INCOME, TYPO]
    else:
        assert table["run_name"].tolist() == [DROP_INCOME, BASE, FEWER_LEAVES, TYPO]


def test_runs_that_name_different_main_metrics_stop_with_a_line_naming_them_unless_one_is_given():
    settings = SETTINGS.assign(main_metric=["auc", "auc", "auc", "log_loss"])

    with pytest.raises(ValueError, match=r"The runs name more than one main_metric: auc, log_loss\. Give one"):
        pipeline.comparison_table(RUNS, settings, METRICS)

    table = pipeline.comparison_table(RUNS, settings, METRICS, main_metric="log_loss")

    assert table["run_name"].tolist() == [BASE, DROP_INCOME, FEWER_LEAVES, TYPO]


def test_runs_that_logged_no_setting_and_no_metric_are_listed_in_the_order_given():
    # Two runs whose settings files could not be read: Snowflake gives a run_name column and nothing else.
    runs = pd.DataFrame({"run_name": [TYPO, BASE], "status": ["FAILED", "FAILED"]})
    nothing_logged = pd.DataFrame({"run_name": [TYPO, BASE]})

    table = pipeline.comparison_table(runs, nothing_logged, nothing_logged)

    assert table.columns.tolist() == ["run_name", "hypothesis", "algorithm", "status"]
    assert table["run_name"].tolist() == [TYPO, BASE]
    assert table["status"].tolist() == ["failed", "failed"]
    assert table[["hypothesis", "algorithm"]].isna().all().all()


# --- read from Snowflake, with stand-ins for the session and the tracking ---


def test_a_snowflake_experiment_that_does_not_exist_yet_reads_back_as_an_empty_table(monkeypatch):
    monkeypatch.setattr(snowflake, "ExperimentTracking", StandInTracking)
    session = StandInSession()

    table = snowflake.read_comparison_table(session, "NEW_PROJECT")

    assert table.empty
    assert table.columns.tolist() == ["run_name", "hypothesis", "algorithm", "status"]
    assert session.runs == {"NEW_PROJECT": {}}
