"""A metric, table or plot of the evaluation that fails is left out, logged, and stops nothing else of the experiment.

Each fault is made by putting ``fail`` in place of one function the
evaluation calls. What still stops an experiment, a fault in the settings,
a check before fitting, an error in fitting and an interrupt, is held here too.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation, evaluation_record, lightgbm_model, plots

from data.pipeline_evaluation_tables import EVALUATION_FILES, LIGHTGBM_EVALUATION_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML


def fail(*args, **kwargs):
    """Stand in for any function of the evaluation, and raise an error of two lines."""
    raise ValueError("Made to fail.\nA second line the log leaves out.")


def interrupt(*args, **kwargs):
    """Stand in for any function of the evaluation, and raise an interrupt, as Ctrl+C does."""
    raise KeyboardInterrupt


def log_lines(tmp_path) -> list[str]:
    """The lines of the log of the record at tmp_path / record."""
    return (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()


def evaluation_files_written(tmp_path) -> list[str]:
    """The evaluation tables and plots the record at tmp_path / record holds, in name order."""
    return sorted(path.name for path in (tmp_path / "record").iterdir() if path.name in LIGHTGBM_EVALUATION_FILES)


# --- a metric that fails -----------------------------------------------------


def test_a_metric_that_raises_is_missing_and_every_other_metric_keeps_its_value(tmp_path, monkeypatch):
    expected = run(tmp_path, name="without_fault")
    monkeypatch.setattr(evaluation, "brier_score_loss", fail)

    metrics = run(tmp_path)

    assert metrics.loc[metrics["metric"] == "brier_score", "value"].isna().all()
    expected.loc[expected["metric"] == "brier_score", "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert (tmp_path / "record" / "run_facts.yaml").is_file()


@pytest.mark.parametrize(
    ("function", "metric"),
    [
        ("_ece", "ece"),
        ("_target_rate_rises", "target_rate_rises"),
        ("_f1_at", "f1_at_0.5"),
        ("_accuracy_at", "accuracy_at_0.5"),
    ],
)
def test_a_metric_of_deciles_or_at_a_threshold_that_raises_is_missing_logged_and_stops_nothing_else(
    tmp_path, monkeypatch, function, metric
):
    settings = copy.deepcopy(EXPERIMENT) | {"thresholds": [0.5]}
    expected = run(tmp_path, settings, name="without_fault")
    monkeypatch.setattr(evaluation, function, fail)

    metrics = run(tmp_path, settings)

    assert metrics.loc[metrics["metric"] == metric, "value"].isna().all()
    expected.loc[expected["metric"] == metric, "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    failed_lines = [line for line in log_lines(tmp_path) if line.startswith("Failed and left out:")]
    assert failed_lines == [f"Failed and left out: metric {metric} on 3 groups of rows: ValueError: Made to fail."]
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES


def test_a_metric_that_fails_on_several_levels_of_a_segment_gets_one_log_line_that_counts_them(tmp_path, monkeypatch):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "min_segment_rows": 1}
    monkeypatch.setattr(evaluation, "brier_score_loss", fail)

    run(tmp_path, settings)

    failed_lines = [line for line in log_lines(tmp_path) if line.startswith("Failed and left out:")]
    # Each of the 3 row sets, all its rows and each of the 3 contract types: 12 groups of rows. The test rows on the
    # two_year contract hold no churner, so their metrics are missing by rule, not failed: 11 groups failed.
    assert failed_lines == ["Failed and left out: metric brier_score on 11 groups of rows: ValueError: Made to fail."]


# --- a table or a plot that fails ----------------------------------------------


def test_a_table_that_raises_is_not_written_nor_its_plot_and_every_other_table_and_plot_is(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_record, "lift_table", fail)

    run(tmp_path)

    expected = sorted(
        set(LIGHTGBM_EVALUATION_FILES) - {"lift_by_decile.csv", "lift_by_decile.png", "cumulative_gains.png"}
    )
    assert evaluation_files_written(tmp_path) == expected
    assert (tmp_path / "record" / "metrics.csv").is_file()


@pytest.mark.parametrize(
    ("table_function", "file_name"),
    [("top_shares_table", "top_shares.csv"), ("confusion_matrix_table", "confusion_matrix.csv")],
)
def test_a_top_shares_table_or_confusion_matrix_that_raises_is_not_written_and_every_other_output_is(
    tmp_path, monkeypatch, table_function, file_name
):
    expected = run(tmp_path, name="without_fault")
    monkeypatch.setattr(evaluation_record, table_function, fail)

    metrics = run(tmp_path)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {file_name})
    assert f"Failed and left out: {file_name}: ValueError: Made to fail." in log_lines(tmp_path)
    pd.testing.assert_frame_equal(metrics, expected)


def test_a_top_share_metric_that_raises_is_missing_and_the_other_metrics_and_tables_keep_their_values(
    tmp_path, monkeypatch
):
    expected = run(tmp_path, name="without_fault")
    monkeypatch.setattr(evaluation, "_lift_top", fail)

    metrics = run(tmp_path)

    is_lift_top = metrics["metric"].str.startswith("lift_top_")
    assert is_lift_top.any() and metrics.loc[is_lift_top, "value"].isna().all()
    expected.loc[is_lift_top, "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    # Each of the 4 default top shares has a line; lift_top_0.1 failed on all the rows of each of the 3 row sets.
    assert "Failed and left out: metric lift_top_0.1 on 3 groups of rows: ValueError: Made to fail." in log_lines(
        tmp_path
    )


def test_a_cumulative_gains_plot_that_raises_is_not_written_and_every_other_output_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "cumulative_gains_plot", fail)

    run(tmp_path)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"cumulative_gains.png"})
    assert "Failed and left out: cumulative_gains.png: ValueError: Made to fail." in log_lines(tmp_path)


def test_a_plot_that_raises_is_not_written_and_every_other_output_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "roc_plot", fail)

    run(tmp_path)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"roc.png"})
    assert (tmp_path / "record" / "metrics.csv").is_file()


def test_lightgbm_importance_that_raises_writes_neither_its_table_nor_its_plot_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(lightgbm_model, "lightgbm_importance_table", fail)

    run(tmp_path)

    assert evaluation_files_written(tmp_path) == EVALUATION_FILES
    assert log_lines(tmp_path)[-2:] == [
        "Failed and left out: lightgbm_importance.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


def test_a_lightgbm_importance_plot_that_raises_is_not_written_and_its_table_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "lightgbm_importance_plot", fail)

    run(tmp_path)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"lightgbm_importance.png"})
    assert "Failed and left out: lightgbm_importance.png: ValueError: Made to fail." in log_lines(tmp_path)


# --- the log and the record ----------------------------------------------------


def test_the_log_names_each_failed_output_and_ends_with_the_count_and_the_record_holds_the_tracebacks(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation_record, "lift_table", fail)
    monkeypatch.setattr(plots, "roc_plot", fail)

    run(tmp_path)

    assert log_lines(tmp_path)[-4:] == [
        "auc on the test rows: 0.6949, on the validation rows: 0.7649 (the main metric).",
        "Failed and left out: lift_by_decile.csv: ValueError: Made to fail.",
        "Failed and left out: roc.png: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 2. Their tracebacks are in failed_outputs.txt.",
    ]
    tracebacks = (tmp_path / "record" / "failed_outputs.txt").read_text(encoding="utf-8")
    assert tracebacks.startswith("lift_by_decile.csv:\nTraceback (most recent call last):")
    assert "\nroc.png:\nTraceback (most recent call last):" in tracebacks
    assert tracebacks.count("ValueError: Made to fail.\nA second line the log leaves out.") == 2
    assert not (tmp_path / "record" / "traceback.txt").exists()


def test_with_no_failure_the_log_has_no_failure_line_and_the_record_no_tracebacks(tmp_path):
    run(tmp_path)

    assert not any(line.startswith(("Failed", "Outputs of the evaluation")) for line in log_lines(tmp_path))
    assert log_lines(tmp_path)[-1] == "auc on the test rows: 0.6949, on the validation rows: 0.7649 (the main metric)."
    assert not (tmp_path / "record" / "failed_outputs.txt").exists()


def test_a_metrics_table_that_raises_outside_a_single_metric_is_not_written_and_every_other_output_is(
    tmp_path, monkeypatch
):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"]}
    # Learning a segment's levels raises: no single metric fails, the metrics table as a whole does.
    monkeypatch.setattr(evaluation, "_column_levels", fail)

    metrics = run(tmp_path, settings)

    assert metrics is None
    assert not (tmp_path / "record" / "metrics.csv").exists()
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert (tmp_path / "record" / "run_facts.yaml").is_file()
    assert log_lines(tmp_path)[-3:] == [
        "auc on the test rows: missing, on the validation rows: missing (the main metric).",
        "Failed and left out: metrics.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


def test_a_metrics_table_that_fails_as_it_is_written_is_left_out_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_record, "write_metrics", fail)

    metrics = run(tmp_path)

    assert metrics is None
    assert not (tmp_path / "record" / "metrics.csv").exists()
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert "Failed and left out: metrics.csv: ValueError: Made to fail." in log_lines(tmp_path)
    assert "auc on the test rows: missing, on the validation rows: missing (the main metric)." in log_lines(tmp_path)


def test_a_main_metric_that_failed_is_logged_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "_auc", fail)

    metrics = run(tmp_path)

    assert metrics.loc[metrics["metric"] == "auc", "value"].isna().all()
    assert "auc on the test rows: missing, on the validation rows: missing (the main metric)." in log_lines(tmp_path)


# --- the batch ---------------------------------------------------------------


def test_a_batch_records_an_experiment_whose_main_metric_failed_as_finished_with_the_value_missing_and_goes_on(
    tmp_path, monkeypatch
):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "a_base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    (experiments / "b_base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    monkeypatch.setattr(evaluation, "_auc", fail)

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    assert table["status"].tolist() == ["finished", "finished"]
    assert table["main_metric"].tolist() == ["auc", "auc"]
    assert table[["test_value", "validation_value"]].isna().all().all()
    assert table["error"].isna().all()


def test_a_batch_records_an_experiment_whose_metrics_table_failed_as_finished_with_the_value_missing(
    tmp_path, monkeypatch
):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    monkeypatch.setattr(evaluation_record, "metrics_table", fail)

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    assert table["status"].tolist() == ["finished"]
    assert table["main_metric"].tolist() == ["auc"]
    assert table[["test_value", "validation_value"]].isna().all().all()
    assert table["error"].isna().all()


# --- what still stops an experiment ------------------------------------------


def test_a_fault_in_the_settings_still_stops_the_experiment(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"seed": "7"}

    with pytest.raises(TypeError, match="Setting 'seed' must be a whole number"):
        run(tmp_path, settings)


def test_a_failed_check_before_fitting_still_stops_the_experiment(tmp_path):
    df = experiment_rows().assign(churned=0)

    with pytest.raises(ValueError, match="single class"):
        run(tmp_path, df=df)


def test_an_error_in_fitting_still_stops_the_experiment(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["hyperparameters"]["num_leaves"] = 1

    with pytest.raises(Exception, match="num_leaves"):
        run(tmp_path, settings)


def test_an_interrupt_in_the_evaluation_still_stops_the_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "brier_score_loss", interrupt)

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path)
