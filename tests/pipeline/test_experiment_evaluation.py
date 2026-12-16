"""The experiment stage writes the lift, calibration and importance tables and the plots into the record."""

import copy
import json
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.record import all_rows_metrics

from data.pipeline_evaluation_tables import LIFT_COLUMNS, PLOT_FILES, PNG_SIGNATURE
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT


def all_rows_value(metrics: pd.DataFrame, column: str, metric: str = "auc", calibration: str = "before") -> pd.Series:
    """One column of the metrics table's rows of all the rows of each row set, for one metric and calibration."""
    is_all = (metrics["segment"] == "(all rows)") & (metrics["metric"] == metric)
    return metrics[is_all & (metrics["calibration"] == calibration)].set_index("row_set")[column]


def decile_mean_predictions(calibration: pd.DataFrame, which: str) -> pd.Series:
    """Each row set's mean prediction, before or after calibration, worked back from its deciles in the calibration table."""
    deciles = calibration[calibration["calibration"] == which].copy()
    deciles["total"] = deciles["n"] * deciles["mean_prediction"]
    sums = deciles.groupby("row_set", sort=False)[["total", "n"]].sum()
    return sums["total"] / sums["n"]


def test_run_experiment_writes_a_lift_table_whose_deciles_hold_every_row_of_each_row_set(tmp_path):
    metrics = run(tmp_path)

    lift = pd.read_csv(tmp_path / "record" / "lift_by_decile.csv")

    assert list(lift.columns) == LIFT_COLUMNS
    assert lift["decile"].tolist() == list(range(1, 11)) * 3
    by_row_set = lift.groupby("row_set", sort=False)[["n", "n_positive"]].sum()
    assert by_row_set.index.tolist() == ["training", "validation", "test"]
    pd.testing.assert_series_equal(by_row_set["n"], all_rows_value(metrics, "n"), check_names=False)
    pd.testing.assert_series_equal(by_row_set["n_positive"], all_rows_value(metrics, "n_positive"), check_names=False)


def test_the_last_decile_of_each_row_set_in_the_record_reaches_all_its_rows_with_capture_rate_and_lift_1(tmp_path):
    metrics = run(tmp_path)

    lift = pd.read_csv(tmp_path / "record" / "lift_by_decile.csv")

    last = lift.groupby("row_set", sort=False).tail(1).set_index("row_set")
    pd.testing.assert_series_equal(last["cumulative_n"], all_rows_value(metrics, "n"), check_names=False)
    pd.testing.assert_series_equal(
        last["cumulative_n_positive"], all_rows_value(metrics, "n_positive"), check_names=False
    )
    assert last["capture_rate"].tolist() == pytest.approx([1, 1, 1])
    assert last["cumulative_lift"].tolist() == pytest.approx([1, 1, 1])
    assert (lift["lift_low"] <= lift["lift"]).all() and (lift["lift"] <= lift["lift_high"]).all()


def test_run_experiment_writes_a_calibration_table_whose_deciles_average_to_the_mean_prediction(tmp_path):
    metrics = run(tmp_path)

    calibration = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")

    assert list(calibration.columns) == ["row_set", "calibration", "decile", "n", "mean_prediction", "target_rate"]
    assert set(calibration["calibration"]) == {"before"}
    mean_prediction = all_rows_value(metrics, "value", "mean_prediction")
    pd.testing.assert_series_equal(decile_mean_predictions(calibration, "before"), mean_prediction, check_names=False)


def test_run_experiment_with_calibration_writes_the_calibration_table_before_and_after_it(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"calibrate": True, "calibration_method": "isotonic"}

    metrics = run(tmp_path, settings)

    calibration = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")
    before = calibration[calibration["calibration"] == "before"].reset_index(drop=True)
    after = calibration[calibration["calibration"] == "after"].reset_index(drop=True)
    # The same deciles, of the predictions before calibration, so the same rows and target rates.
    pd.testing.assert_frame_equal(
        after[["row_set", "decile", "n", "target_rate"]], before[["row_set", "decile", "n", "target_rate"]]
    )
    for which in ["before", "after"]:
        mean_prediction = all_rows_value(metrics, "value", "mean_prediction", which)
        pd.testing.assert_series_equal(decile_mean_predictions(calibration, which), mean_prediction, check_names=False)


def decile_ece(calibration: pd.DataFrame, which: str) -> pd.Series:
    """Each row set's expected calibration error, before or after calibration, worked out from the calibration table."""
    deciles = calibration[calibration["calibration"] == which].copy()
    deciles["weighted_gap"] = deciles["n"] * (deciles["mean_prediction"] - deciles["target_rate"]).abs()
    sums = deciles.groupby("row_set", sort=False)[["weighted_gap", "n"]].sum()
    return sums["weighted_gap"] / sums["n"]


def test_the_ece_of_each_row_set_before_and_after_calibration_is_the_one_worked_out_from_the_calibration_table(
    tmp_path,
):
    settings = copy.deepcopy(EXPERIMENT) | {"calibrate": True, "calibration_method": "isotonic"}

    metrics = run(tmp_path, settings)

    calibration = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")
    for which in ["before", "after"]:
        ece = all_rows_value(metrics, "value", "ece", which)
        pd.testing.assert_series_equal(ece, decile_ece(calibration, which), check_names=False)


def test_the_new_metrics_of_all_the_rows_are_logged_to_a_run_as_the_other_metrics_are(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"calibrate": True, "thresholds": [0.5]}

    metrics = run(tmp_path, settings)

    logged = all_rows_metrics(metrics)
    for metric in ["accuracy_always_no", "ece", "target_rate_rises", "f1_at_0.5", "accuracy_at_0.5"]:
        for row_set in ["training", "validation", "test"]:
            assert f"{metric}_{row_set}" in logged
            assert f"{metric}_{row_set}_calibrated" in logged


def test_run_experiment_writes_the_importance_of_each_feature_on_the_test_rows(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"

    run(tmp_path)

    importance = pd.read_csv(tmp_path / "record" / "importance.csv")
    with open(tmp_path / "record" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    learned = json.loads((tmp_path / "record" / "treatment.json").read_text(encoding="utf-8"))[0]["learned"]

    def score_rows(rows: pd.DataFrame):
        return model.predict_proba(pipeline.apply_categories(rows, learned))[:, 1]

    features = df.loc[test_rows, EXPERIMENT["features"]]
    expected = pipeline.importance_table(score_rows, features, df["churned"], EXPERIMENT["seed"])
    pd.testing.assert_frame_equal(importance, expected)
    assert sorted(importance["feature"]) == sorted(EXPERIMENT["features"])


def test_run_experiment_gives_the_same_importance_table_for_the_same_data_settings_and_seed(tmp_path):
    run(tmp_path, name="first")
    run(tmp_path, name="second")

    first = pd.read_csv(tmp_path / "first" / "importance.csv")
    second = pd.read_csv(tmp_path / "second" / "importance.csv")
    pd.testing.assert_frame_equal(first, second)


def test_run_experiment_writes_the_plots_as_png_without_opening_a_figure(tmp_path, shown_figures):
    run(tmp_path)

    for name in PLOT_FILES:
        assert (tmp_path / "record" / name).read_bytes()[:8] == PNG_SIGNATURE
    plt.show()
    assert plt.get_fignums() == []
    assert shown_figures == []
