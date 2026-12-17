"""write_evaluation writes the whole evaluation part of an experiment's record: the metrics table, the evaluation tables
and plots, LightGBM's built-in importance, and the evaluation's log lines. A metric, table or plot that fails is left
out and logged, and stops nothing else.

Each fault is made by putting ``fail`` in place of one function in the
module that does the work: a metric or a table in the evaluation module, a
plot in the plots module, LightGBM's built-in importance in its model's
module, the writing of the metrics table in the record module.

The rows are the hand-built scored rows of SCORED_DECILES. By hand, the
test rows all have the same prediction, so their AUC is 0.5; of the 6 pairs
of a positive and a negative validation row, the positive row has the
higher prediction in 5, so their AUC is 5 / 6 = 0.8333.
"""

import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit.pipeline import evaluation, evaluation_record, lightgbm_model, plots, record
from at_ds_toolkit.pipeline.algorithms import fit_model
from at_ds_toolkit.pipeline.evaluation_record import write_evaluation

from data.pipeline_evaluation_tables import (
    EVALUATION_FILES,
    LIGHTGBM_EVALUATION_FILES,
    LIGHTGBM_FILES,
    SCORED_DECILES,
    SCORED_PLANS,
)
from data.pipeline_settings import EXPERIMENT_RESOLVED

# LightGBM with the hyperparameters of EXPERIMENT, on the scored rows of SCORED_DECILES: their target, and their
# predictions as the one feature, with no treatment step.
LIGHTGBM = copy.deepcopy(EXPERIMENT_RESOLVED) | {"target": "target", "features": ["prediction"], "treatment": []}
# Logistic regression on the same rows.
LOGISTIC = LIGHTGBM | {"algorithm": "logistic", "hyperparameters": {}}


def fail(*args, **kwargs):
    """Stand in for any function of the evaluation, and raise an error of two lines."""
    raise ValueError("Made to fail.\nA second line the log leaves out.")


def interrupt(*args, **kwargs):
    """Stand in for any function of the evaluation, and raise an interrupt, as Ctrl+C does."""
    raise KeyboardInterrupt


def evaluate(tmp_path, settings: dict, name: str = "record") -> pd.DataFrame | None:
    """Call write_evaluation on the scored rows of SCORED_DECILES, with their plans, into tmp_path / name, and return
    what it returns.

    The predictions are those of SCORED_DECILES, with calibrate off, so the
    model is also the fitted model. The model of settings, fitted on the
    training rows with the predictions as its one feature, is read only by
    the importance tables.
    """
    df = pd.DataFrame(SCORED_DECILES).assign(plan=SCORED_PLANS)
    row_sets, y = df["row_set"], df["target"]
    x = df[settings["features"]]
    training = row_sets == "training"
    model = fit_model(settings["algorithm"], x[training], y[training], settings["hyperparameters"], settings["seed"])
    folder = tmp_path / name
    folder.mkdir()
    return write_evaluation(folder, settings, df, row_sets, y, df["prediction"], model, model, [])


def files_written(tmp_path) -> list[str]:
    """The files of the record at tmp_path / record, in name order."""
    return sorted(path.name for path in (tmp_path / "record").iterdir())


def evaluation_files_written(tmp_path) -> list[str]:
    """The evaluation tables and plots the record at tmp_path / record holds, in name order."""
    return sorted(path.name for path in (tmp_path / "record").iterdir() if path.name in LIGHTGBM_EVALUATION_FILES)


def log_lines(tmp_path) -> list[str]:
    """The lines of the log of the record at tmp_path / record."""
    return (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()


def failed_lines(tmp_path) -> list[str]:
    """The lines of the log of the record at tmp_path / record that name an output that failed."""
    return [line for line in log_lines(tmp_path) if line.startswith("Failed and left out:")]


# --- what write_evaluation writes --------------------------------------------


def test_write_evaluation_is_the_only_public_function_of_its_module():
    public = [
        name
        for name, value in vars(evaluation_record).items()
        if inspect.isfunction(value) and value.__module__ == evaluation_record.__name__ and not name.startswith("_")
    ]

    assert public == ["write_evaluation"]


def test_write_evaluation_writes_the_metrics_table_every_evaluation_table_and_plot_and_returns_the_metrics_table(
    tmp_path,
):
    metrics = evaluate(tmp_path, LOGISTIC)

    assert files_written(tmp_path) == sorted(["metrics.csv", "metrics_key.csv", "log.txt", *EVALUATION_FILES])
    # metrics.csv is the metrics table rounded to 3 decimals.
    written = pd.read_csv(tmp_path / "record" / "metrics.csv")
    pd.testing.assert_frame_equal(written, metrics, check_dtype=False, check_exact=False, rtol=0, atol=0.0005)


def test_write_evaluation_writes_lightgbms_built_in_importance_for_lightgbm(tmp_path):
    evaluate(tmp_path, LIGHTGBM)

    assert files_written(tmp_path) == sorted(
        ["metrics.csv", "metrics_key.csv", "log.txt", *EVALUATION_FILES, *LIGHTGBM_FILES]
    )


def test_write_evaluation_logs_the_lift_table_of_the_test_rows_then_the_main_metric(tmp_path):
    evaluate(tmp_path, LOGISTIC)

    lines = log_lines(tmp_path)
    assert lines[0] == "The lift table of the test rows:"
    assert lines[1].split() == ["decile", "n", "n_positive", "target_rate", "lift", "lift_low", "lift_high"] + [
        "cumulative_share",
        "capture_rate",
        "cumulative_lift",
    ]
    # The 10 tied test rows are all in decile 10, 2 of them positive: target rate 0.2, the test rows' baseline.
    assert lines[2].split()[:6] == ["10", "10", "2", "0.200", "1.000", "0.283"]
    assert lines[3:] == ["auc on the test rows: 0.5000, on the validation rows: 0.8333 (the main metric)."]


# --- a metric that fails -----------------------------------------------------


def test_a_metric_that_raises_is_missing_and_every_other_metric_keeps_its_value(tmp_path, monkeypatch):
    expected = evaluate(tmp_path, LIGHTGBM, name="without_fault")
    monkeypatch.setattr(evaluation, "brier_score_loss", fail)

    metrics = evaluate(tmp_path, LIGHTGBM)

    assert expected.loc[expected["metric"] == "brier_score", "value"].notna().all()
    assert metrics.loc[metrics["metric"] == "brier_score", "value"].isna().all()
    expected.loc[expected["metric"] == "brier_score", "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES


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
    settings = LIGHTGBM | {"thresholds": [0.5]}
    expected = evaluate(tmp_path, settings, name="without_fault")
    monkeypatch.setattr(evaluation, function, fail)

    metrics = evaluate(tmp_path, settings)

    assert expected.loc[expected["metric"] == metric, "value"].notna().all()
    assert metrics.loc[metrics["metric"] == metric, "value"].isna().all()
    expected.loc[expected["metric"] == metric, "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    assert failed_lines(tmp_path) == [
        f"Failed and left out: metric {metric} on 3 groups of rows: ValueError: Made to fail."
    ]
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES


def test_a_metric_that_fails_on_several_levels_of_a_segment_gets_one_log_line_that_counts_them(tmp_path, monkeypatch):
    settings = LIGHTGBM | {"segments": ["plan"], "min_segment_rows": 1}
    monkeypatch.setattr(evaluation, "brier_score_loss", fail)

    evaluate(tmp_path, settings)

    # Each of the 3 row sets, all its rows and each of the 2 plans: 9 groups of rows. The validation rows on the plus
    # plan hold no positive row, so their metrics are missing by rule, not failed: 8 groups failed.
    assert failed_lines(tmp_path) == [
        "Failed and left out: metric brier_score on 8 groups of rows: ValueError: Made to fail."
    ]


def test_a_top_share_metric_that_raises_is_missing_and_the_other_metrics_and_tables_keep_their_values(
    tmp_path, monkeypatch
):
    # The default top shares, and the top half, the one whose lift the training rows give: every smaller top share is
    # raised to 10 rows, more than it asks for, so its lift is missing by rule.
    settings = LIGHTGBM | {"top_shares": [0.01, 0.05, 0.1, 0.25, 0.5]}
    expected = evaluate(tmp_path, settings, name="without_fault")
    monkeypatch.setattr(evaluation, "_lift_top", fail)

    metrics = evaluate(tmp_path, settings)

    is_lift_top = metrics["metric"].str.startswith("lift_top_")
    assert expected.loc[is_lift_top, "value"].notna().any()
    assert metrics.loc[is_lift_top, "value"].isna().all()
    expected.loc[is_lift_top, "value"] = np.nan
    pd.testing.assert_frame_equal(metrics, expected)
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    # Each of the 5 top shares has a line; lift_top_0.1 failed on all the rows of each of the 3 row sets.
    assert "Failed and left out: metric lift_top_0.1 on 3 groups of rows: ValueError: Made to fail." in log_lines(
        tmp_path
    )


def test_a_main_metric_that_failed_is_logged_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "_auc", fail)

    metrics = evaluate(tmp_path, LIGHTGBM)

    assert metrics.loc[metrics["metric"] == "auc", "value"].isna().all()
    assert "auc on the test rows: missing, on the validation rows: missing (the main metric)." in log_lines(tmp_path)


def test_an_interrupt_in_the_evaluation_still_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "brier_score_loss", interrupt)

    with pytest.raises(KeyboardInterrupt):
        evaluate(tmp_path, LIGHTGBM)


# --- the metrics table that fails as a whole -----------------------------------


def test_a_metrics_table_that_raises_outside_a_single_metric_is_not_written_and_every_other_output_is(
    tmp_path, monkeypatch
):
    settings = LIGHTGBM | {"segments": ["plan"]}
    # Learning a segment's levels raises: no single metric fails, the metrics table as a whole does.
    monkeypatch.setattr(evaluation, "_column_levels", fail)

    metrics = evaluate(tmp_path, settings)

    assert metrics is None
    assert not (tmp_path / "record" / "metrics.csv").exists()
    assert not (tmp_path / "record" / "metrics_key.csv").exists()
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert log_lines(tmp_path)[-3:] == [
        "auc on the test rows: missing, on the validation rows: missing (the main metric).",
        "Failed and left out: metrics.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


def test_a_metrics_table_that_fails_as_it_is_written_is_left_out_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "write_metrics", fail)

    metrics = evaluate(tmp_path, LIGHTGBM)

    assert metrics is None
    assert not (tmp_path / "record" / "metrics.csv").exists()
    assert not (tmp_path / "record" / "metrics_key.csv").exists()
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert "Failed and left out: metrics.csv: ValueError: Made to fail." in log_lines(tmp_path)
    assert "auc on the test rows: missing, on the validation rows: missing (the main metric)." in log_lines(tmp_path)


# --- the key metrics table that fails -------------------------------------------


def test_a_key_metrics_table_that_raises_is_not_written_and_logged_and_every_other_output_is(tmp_path, monkeypatch):
    expected = evaluate(tmp_path, LIGHTGBM, name="without_fault")
    monkeypatch.setattr(evaluation, "key_metrics_table", fail)

    metrics = evaluate(tmp_path, LIGHTGBM)

    assert (tmp_path / "without_fault" / "metrics_key.csv").is_file()
    assert not (tmp_path / "record" / "metrics_key.csv").exists()
    assert files_written(tmp_path) == sorted(
        ["metrics.csv", "log.txt", "failed_outputs.txt", *EVALUATION_FILES, *LIGHTGBM_FILES]
    )
    pd.testing.assert_frame_equal(metrics, expected)
    assert log_lines(tmp_path)[-3:] == [
        "auc on the test rows: 0.5000, on the validation rows: 0.8333 (the main metric).",
        "Failed and left out: metrics_key.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


# --- a table or a plot that fails ----------------------------------------------


def test_a_table_that_raises_is_not_written_nor_its_plot_and_every_other_table_and_plot_is(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "lift_table", fail)

    evaluate(tmp_path, LIGHTGBM)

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
    expected = evaluate(tmp_path, LIGHTGBM, name="without_fault")
    monkeypatch.setattr(evaluation, table_function, fail)

    metrics = evaluate(tmp_path, LIGHTGBM)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {file_name})
    assert f"Failed and left out: {file_name}: ValueError: Made to fail." in log_lines(tmp_path)
    pd.testing.assert_frame_equal(metrics, expected)


def test_a_cumulative_gains_plot_that_raises_is_not_written_and_every_other_output_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "cumulative_gains_plot", fail)

    evaluate(tmp_path, LIGHTGBM)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"cumulative_gains.png"})
    assert "Failed and left out: cumulative_gains.png: ValueError: Made to fail." in log_lines(tmp_path)


def test_a_plot_that_raises_is_not_written_and_every_other_output_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "roc_plot", fail)

    evaluate(tmp_path, LIGHTGBM)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"roc.png"})
    assert (tmp_path / "record" / "metrics.csv").is_file()


def test_lightgbm_importance_that_raises_writes_neither_its_table_nor_its_plot_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(lightgbm_model, "lightgbm_importance_table", fail)

    evaluate(tmp_path, LIGHTGBM)

    assert evaluation_files_written(tmp_path) == EVALUATION_FILES
    assert log_lines(tmp_path)[-2:] == [
        "Failed and left out: lightgbm_importance.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


def test_a_lightgbm_importance_plot_that_raises_is_not_written_and_its_table_is(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "lightgbm_importance_plot", fail)

    evaluate(tmp_path, LIGHTGBM)

    assert evaluation_files_written(tmp_path) == sorted(set(LIGHTGBM_EVALUATION_FILES) - {"lightgbm_importance.png"})
    assert "Failed and left out: lightgbm_importance.png: ValueError: Made to fail." in log_lines(tmp_path)


# --- the log and the record ----------------------------------------------------


def test_the_log_names_each_failed_output_and_ends_with_the_count_and_the_record_holds_the_tracebacks(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "lift_table", fail)
    monkeypatch.setattr(plots, "roc_plot", fail)

    evaluate(tmp_path, LIGHTGBM)

    assert log_lines(tmp_path)[-4:] == [
        "auc on the test rows: 0.5000, on the validation rows: 0.8333 (the main metric).",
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
    evaluate(tmp_path, LIGHTGBM)

    assert not any(line.startswith(("Failed", "Outputs of the evaluation")) for line in log_lines(tmp_path))
    assert log_lines(tmp_path)[-1] == "auc on the test rows: 0.5000, on the validation rows: 0.8333 (the main metric)."
    assert not (tmp_path / "record" / "failed_outputs.txt").exists()
