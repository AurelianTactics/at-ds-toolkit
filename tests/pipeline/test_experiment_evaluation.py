"""The experiment stage writes the lift, top shares, confusion matrix, calibration and importance tables and the plots
into the record."""

import copy
import io
import math
import re

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation
from at_ds_toolkit.pipeline.record import all_rows_metrics

from data.pipeline_evaluation_tables import (
    CONFUSION_MATRIX_COLUMNS,
    LIFT_COLUMNS,
    PLOT_FILES,
    PNG_SIGNATURE,
    TOP_SHARES_COLUMNS,
)
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import model_scores, run, saved_model
from data.pipeline_settings import EXPERIMENT

# The columns of the lift table the log gives for the test rows, in its order: the owner's, the lift interval and the
# cumulative share of the rows.
LOGGED_LIFT_COLUMNS = [
    "decile",
    "n",
    "n_positive",
    "target_rate",
    "lift",
    "lift_low",
    "lift_high",
    "cumulative_share",
    "capture_rate",
    "cumulative_lift",
]


# An experiment with calibrate on, by isotonic, whose many tied predictions make its deciles differ most from those of
# the base model.
CALIBRATED = {"calibrate": True, "calibration_method": "isotonic"}

# The row sets in the order every output lists them: the test rows, which a model is judged by, first.
ROW_SET_ORDER = ["test", "training", "validation"]


def all_rows_value(metrics: pd.DataFrame, column: str, metric: str = "auc") -> pd.Series:
    """One column of the metrics table's rows of all the rows of each row set, for one metric."""
    is_all = (metrics["segment"] == "(all rows)") & (metrics["metric"] == metric)
    return metrics[is_all].set_index("row_set")[column]


def decile_mean_predictions(calibration: pd.DataFrame) -> pd.Series:
    """Each row set's mean prediction, worked back from its deciles in the calibration table."""
    deciles = calibration.copy()
    deciles["total"] = deciles["n"] * deciles["mean_prediction"]
    sums = deciles.groupby("row_set", sort=False)[["total", "n"]].sum()
    return sums["total"] / sums["n"]


def test_run_experiment_writes_a_lift_table_whose_deciles_hold_every_row_of_each_row_set(tmp_path):
    metrics = run(tmp_path)

    lift = pd.read_csv(tmp_path / "record" / "lift_by_decile.csv")

    assert list(lift.columns) == LIFT_COLUMNS
    assert lift["decile"].tolist() == list(range(1, 11)) * 3
    by_row_set = lift.groupby("row_set", sort=False)[["n", "n_positive"]].sum()
    assert by_row_set.index.tolist() == ROW_SET_ORDER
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


def test_the_log_ends_with_the_lift_table_of_the_test_rows_as_in_the_record_then_the_main_metric(tmp_path):
    run(tmp_path)

    lines = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()
    lift = pd.read_csv(tmp_path / "record" / "lift_by_decile.csv")

    header = lines.index("The lift table of the test rows:")
    assert lines[-1].startswith("auc on the test rows: ")
    logged = pd.read_csv(io.StringIO("\n".join(lines[header + 1 : -1])), sep=r"\s+")
    assert logged.columns.tolist() == LOGGED_LIFT_COLUMNS
    expected = lift.loc[lift["row_set"] == "test", LOGGED_LIFT_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(logged, expected, check_dtype=False, check_exact=False, atol=0.0005)


# --- the order of the row sets ----------------------------------------------------

# The evaluation tables of the record, each of which lists the row sets.
EVALUATION_CSVS = [
    "metrics.csv",
    "lift_by_decile.csv",
    "top_shares.csv",
    "confusion_matrix.csv",
    "calibration_by_decile.csv",
]


def runs_of(values: pd.Series) -> list:
    """The values of a column with each run of equal neighbours written once, such as a, b, a for a, a, b, a."""
    return values[values != values.shift()].tolist()


def test_every_evaluation_csv_lists_the_test_rows_then_the_training_rows_then_the_validation_rows(tmp_path):
    run(tmp_path)

    record = tmp_path / "record"
    for name in EVALUATION_CSVS:
        table = pd.read_csv(record / name)
        assert runs_of(table["row_set"]) == ROW_SET_ORDER, name


def test_metrics_csv_gives_every_all_rows_row_then_the_segments_by_row_set_segment_level_and_metric(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {
        "segments": ["tenure_months", "contract_type"],
        "thresholds": [0.5],
        "top_shares": [0.1],
    }
    run(tmp_path, settings)

    metrics = pd.read_csv(tmp_path / "record" / "metrics.csv", keep_default_na=False)

    names = evaluation.metric_names([0.5], [0.1])
    in_test = metrics[metrics["row_set"] == "test"]
    tenure_levels = runs_of(in_test.loc[in_test["segment"] == "tenure_months", "level"])
    levels = {"tenure_months": tenure_levels, "contract_type": ["monthly", "yearly", "two_year"]}
    all_rows = [[row_set, "(all rows)", "(all rows)", metric] for row_set in ROW_SET_ORDER for metric in names]
    segment_rows = [
        [row_set, segment, level, metric]
        for row_set in ROW_SET_ORDER
        for segment in ["tenure_months", "contract_type"]
        for level in levels[segment]
        for metric in names
    ]
    assert len(tenure_levels) > 1
    assert metrics[["row_set", "segment", "level", "metric"]].values.tolist() == all_rows + segment_rows


def test_the_log_and_the_run_facts_list_the_test_rows_then_the_training_rows_then_the_validation_rows(tmp_path):
    run(tmp_path)

    record = tmp_path / "record"
    log = (record / "log.txt").read_text(encoding="utf-8")
    line = next(line for line in log.splitlines() if line.startswith("Row sets by the hash of"))
    assert re.findall(r"[\d,]+ (\w+) rows \(target rate", line) == ROW_SET_ORDER
    facts = yaml.safe_load((record / "run_facts.yaml").read_text(encoding="utf-8"))
    assert list(facts["row_sets"]) == ROW_SET_ORDER


def all_rows_metric(metrics: pd.DataFrame, metric: str, row_set: str) -> float:
    """One metric's value on all the rows of one row set."""
    return all_rows_value(metrics, "value", metric)[row_set]


# --- top shares and the confusion matrix ------------------------------------------


def test_a_settings_file_without_top_shares_writes_the_top_shares_table_of_the_default_top_shares(tmp_path):
    metrics = run(tmp_path)

    top_shares = pd.read_csv(tmp_path / "record" / "top_shares.csv")

    assert list(top_shares.columns) == TOP_SHARES_COLUMNS
    assert top_shares[["row_set", "top_share"]].values.tolist() == [
        [row_set, share] for row_set in ROW_SET_ORDER for share in [0.01, 0.05, 0.1, 0.25]
    ]
    rows = all_rows_value(metrics, "n")
    expected = (top_shares["n"] / top_shares["row_set"].map(rows)).tolist()
    assert top_shares["share"].tolist() == pytest.approx(expected, abs=0.0005)
    # Every row set has more than 10 rows, and its top 0.01 asks for fewer, so it holds at least 10.
    assert (top_shares.loc[top_shares["top_share"] == 0.01, "n"] >= 10).all()


def test_each_top_share_metric_is_that_of_the_top_shares_table_and_missing_where_the_top_share_was_widened(tmp_path):
    metrics = run(tmp_path)

    top_shares = pd.read_csv(tmp_path / "record" / "top_shares.csv")

    rows = all_rows_value(metrics, "n")
    widened = 0
    for row in top_shares.itertuples():
        lift = all_rows_metric(metrics, f"lift_top_{row.top_share}", row.row_set)
        capture_rate = all_rows_metric(metrics, f"capture_rate_top_{row.top_share}", row.row_set)
        if row.n > math.ceil(round(row.top_share * rows[row.row_set], 9)):
            widened += 1
            assert math.isnan(lift) and math.isnan(capture_rate)
        else:
            # The metrics table keeps full precision; top_shares.csv is rounded to 3 decimals.
            assert lift == pytest.approx(row.lift, abs=0.0005)
            assert capture_rate == pytest.approx(row.capture_rate, abs=0.0005)
    # The top 0.01 of each row set is raised to 10 rows at least, so at least those 3 are widened.
    assert widened >= 3


def test_run_experiment_writes_a_confusion_matrix_whose_counts_add_up_and_agree_with_precision_and_recall(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"thresholds": [0.2, 0.5], "top_shares": [0.1, 0.25]}
    metrics = run(tmp_path, settings)

    confusion = pd.read_csv(tmp_path / "record" / "confusion_matrix.csv")
    top_shares = pd.read_csv(tmp_path / "record" / "top_shares.csv").set_index(["row_set", "top_share"])

    assert list(confusion.columns) == CONFUSION_MATRIX_COLUMNS
    assert confusion[["row_set", "cut", "cut_value"]].values.tolist() == [
        [row_set, cut, value]
        for row_set in ROW_SET_ORDER
        for cut, value in [("threshold", 0.2), ("threshold", 0.5), ("top share", 0.1), ("top share", 0.25)]
    ]
    cells = ["true_positives", "false_positives", "false_negatives", "true_negatives"]
    counts = confusion[cells].sum(axis="columns")
    assert counts.tolist() == confusion["n"].tolist() == confusion["row_set"].map(all_rows_value(metrics, "n")).tolist()
    # Each share is its count over n, and the four add up to 1, to the rounding of the file.
    for cell in cells:
        expected = (confusion[cell] / confusion["n"]).tolist()
        assert confusion[f"{cell}_share"].tolist() == pytest.approx(expected, abs=0.0006)
    shares = confusion[[f"{cell}_share" for cell in cells]].sum(axis="columns")
    assert shares.tolist() == pytest.approx([1.0] * len(confusion), abs=0.002)
    for row in confusion.itertuples():
        worked = row.true_positives + row.false_positives
        if row.cut == "threshold":
            precision = all_rows_metric(metrics, f"precision_at_{row.cut_value}", row.row_set)
            recall = all_rows_metric(metrics, f"recall_at_{row.cut_value}", row.row_set)
            assert recall == pytest.approx(row.true_positives / (row.true_positives + row.false_negatives))
            if worked:
                assert precision == pytest.approx(row.true_positives / worked)
            else:
                assert math.isnan(precision)
        else:
            top_share = top_shares.loc[(row.row_set, row.cut_value)]
            assert (worked, row.true_positives) == (top_share["n"], top_share["n_positive"])


@pytest.mark.parametrize("file_name", ["lift_by_decile.csv", "top_shares.csv"])
def test_each_lift_in_the_record_is_its_target_rate_over_the_baseline_of_its_row_set(tmp_path, file_name):
    metrics = run(tmp_path)

    table = pd.read_csv(tmp_path / "record" / file_name)

    assert list(table.columns).index("baseline") == list(table.columns).index("target_rate") + 1
    # The baseline is the row set's, the same on every row of it, to the rounding of the file.
    baselines = table["row_set"].map(all_rows_value(metrics, "value", "baseline"))
    assert table["baseline"].tolist() == pytest.approx(baselines.tolist(), abs=0.0006)
    # Each lift is its target rate over that baseline: the target rate and the lift each off by 0.0005 at most.
    assert table["lift"].tolist() == pytest.approx((table["target_rate"] / baselines).tolist(), abs=0.01)


def test_an_empty_list_of_top_shares_gives_no_top_share_rows_and_no_top_share_metrics(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"thresholds": [0.5], "top_shares": []}
    metrics = run(tmp_path, settings)

    top_shares = pd.read_csv(tmp_path / "record" / "top_shares.csv")
    confusion = pd.read_csv(tmp_path / "record" / "confusion_matrix.csv")

    assert list(top_shares.columns) == TOP_SHARES_COLUMNS
    assert top_shares.empty
    assert confusion["cut"].unique().tolist() == ["threshold"]
    assert not metrics["metric"].str.contains("_top_").any()


def test_the_top_share_metrics_of_a_calibrated_experiment_are_logged_to_a_run_once_under_their_plain_names(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"calibrate": True, "top_shares": [0.25], "main_metric": "lift_top_0.25"}
    metrics = run(tmp_path, settings)

    logged = all_rows_metrics(metrics)

    for row_set in ["training", "validation", "test"]:
        for metric in ["lift_top_0.25", "capture_rate_top_0.25"]:
            value = all_rows_metric(metrics, metric, row_set)
            assert logged.get(f"{metric}_{row_set}", math.nan) == pytest.approx(value, nan_ok=True)
    assert "lift_top_0.25_test" in logged
    assert not any(name.endswith("_calibrated") for name in logged)
    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert "lift_top_0.25 on the test rows:" in log


def test_a_fault_of_top_shares_stops_the_experiment_before_any_file_is_written(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"top_shares": [0.1, 1.5]}

    with pytest.raises(ValueError, match=r"^Setting 'top_shares' must hold numbers above 0 and below 1, not 1\.5\.$"):
        run(tmp_path, settings)

    assert not (tmp_path / "record").exists()


# --- the key metrics ----------------------------------------------------------------


def test_run_experiment_writes_the_key_metrics_of_each_row_set_as_metrics_csv_gives_them_for_all_its_rows(tmp_path):
    run(tmp_path)

    key = pd.read_csv(tmp_path / "record" / "metrics_key.csv")
    metrics = pd.read_csv(tmp_path / "record" / "metrics.csv")

    assert list(key.columns) == ["metric", "test", "training", "validation"]
    # The default top shares, 0.01, 0.05, 0.1 and 0.25, in that order.
    assert key["metric"].tolist() == [
        "auc",
        "lift_top_0.01",
        "capture_rate_top_0.01",
        "lift_top_0.05",
        "capture_rate_top_0.05",
        "lift_top_0.1",
        "capture_rate_top_0.1",
        "lift_top_0.25",
        "capture_rate_top_0.25",
        "baseline",
        "target_rate_rises",
    ]
    for row in key.itertuples():
        for row_set in ["test", "training", "validation"]:
            expected = all_rows_metric(metrics, row.metric, row_set)
            assert getattr(row, row_set) == pytest.approx(expected, nan_ok=True)
    # The top 0.01 of each row set is raised to 10 rows, more than it asks for, so its lift is missing, and written so.
    by_metric = key.set_index("metric")
    assert by_metric.loc["lift_top_0.01"].isna().all()
    assert by_metric.loc["auc"].notna().all()


@pytest.mark.parametrize(
    ("top_shares", "top_share_rows"),
    [
        ([0.25, 0.05], ["lift_top_0.25", "capture_rate_top_0.25", "lift_top_0.05", "capture_rate_top_0.05"]),
        ([], []),
    ],
)
def test_the_key_metrics_follow_the_top_shares_of_the_settings_in_their_order(tmp_path, top_shares, top_share_rows):
    settings = copy.deepcopy(EXPERIMENT) | {"top_shares": top_shares}
    run(tmp_path, settings)

    key = pd.read_csv(tmp_path / "record" / "metrics_key.csv")

    assert key["metric"].tolist() == ["auc", *top_share_rows, "baseline", "target_rate_rises"]


# --- rounding as the files are written ---------------------------------------------

# The evaluation tables the record writes rounded to 3 decimals.
ROUNDED_CSVS = [
    "metrics.csv",
    "metrics_key.csv",
    "lift_by_decile.csv",
    "top_shares.csv",
    "confusion_matrix.csv",
    "calibration_by_decile.csv",
]
# The columns that name a row by a setting's value, which keep the value the settings give.
NAMING_COLUMNS = ["top_share", "cut_value"]


def most_decimals(table: pd.DataFrame, skip: list[str]) -> int:
    """The most decimals any number of the table's number columns has, leaving out the columns of ``skip``."""
    numbers = table.select_dtypes("number").drop(columns=skip, errors="ignore")
    values = numbers.stack().dropna()
    return max((len(f"{value!r}".partition(".")[2]) for value in values.tolist()), default=0)


def test_the_evaluation_csvs_are_rounded_to_3_decimals_and_the_values_that_name_a_row_keep_the_settings(tmp_path):
    # A threshold and a top share of 4 decimals each: the rows they name keep them whole.
    settings = copy.deepcopy(EXPERIMENT) | {"thresholds": [0.2345], "top_shares": [0.1234, 0.25]}
    run(tmp_path, settings)

    record = tmp_path / "record"
    for name in ROUNDED_CSVS:
        table = pd.read_csv(record / name)
        assert most_decimals(table, NAMING_COLUMNS) <= 3, name
    top_shares = pd.read_csv(record / "top_shares.csv")
    assert top_shares["top_share"].unique().tolist() == [0.1234, 0.25]
    confusion = pd.read_csv(record / "confusion_matrix.csv")
    assert confusion["cut_value"].unique().tolist() == [0.2345, 0.1234, 0.25]


def test_importance_csv_and_the_metrics_table_returned_are_not_rounded(tmp_path):
    metrics = run(tmp_path)

    record = tmp_path / "record"
    assert most_decimals(pd.read_csv(record / "importance.csv"), []) > 3
    assert most_decimals(metrics[["value"]], []) > 3
    written = pd.read_csv(record / "metrics.csv")
    assert written["value"].tolist() == pytest.approx(metrics["value"].round(3).tolist(), nan_ok=True)


# --- the calibration table --------------------------------------------------------


def test_run_experiment_writes_a_calibration_table_whose_deciles_average_to_the_mean_prediction(tmp_path):
    metrics = run(tmp_path)

    calibration = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")

    assert list(calibration.columns) == ["row_set", "decile", "n", "mean_prediction", "target_rate"]
    mean_prediction = all_rows_value(metrics, "value", "mean_prediction")
    # Each decile's mean prediction is rounded to 3 decimals in the file, so their average is off by 0.0005 at most.
    pd.testing.assert_series_equal(
        decile_mean_predictions(calibration), mean_prediction, check_names=False, rtol=0, atol=0.0005
    )


def test_run_experiment_with_calibration_writes_the_calibration_table_of_the_calibrated_models_deciles(tmp_path):
    df = experiment_rows()

    metrics = run(tmp_path, copy.deepcopy(EXPERIMENT) | CALIBRATED, df)

    calibration = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")
    record = tmp_path / "record"
    scores = model_scores(saved_model(record), record, df)
    expected = pipeline.calibration_table(row_sets, df["churned"], scores)
    # The file is rounded to 3 decimals.
    pd.testing.assert_frame_equal(calibration, expected, rtol=0, atol=0.0005)
    mean_prediction = all_rows_value(metrics, "value", "mean_prediction")
    pd.testing.assert_series_equal(
        decile_mean_predictions(calibration), mean_prediction, check_names=False, rtol=0, atol=0.0005
    )


def decile_ece(calibration: pd.DataFrame) -> pd.Series:
    """Each row set's expected calibration error, worked out from the calibration table."""
    deciles = calibration.copy()
    deciles["weighted_gap"] = deciles["n"] * (deciles["mean_prediction"] - deciles["target_rate"]).abs()
    sums = deciles.groupby("row_set", sort=False)[["weighted_gap", "n"]].sum()
    return sums["weighted_gap"] / sums["n"]


def decile_target_rate_rises(calibration: pd.DataFrame) -> pd.Series:
    """Each row set's count of deciles with a higher target rate than the decile before, from the calibration table."""
    return calibration.groupby("row_set", sort=False)["target_rate"].agg(lambda rates: int((rates.diff() > 0).sum()))


@pytest.mark.parametrize("calibration", [{}, CALIBRATED], ids=["uncalibrated", "calibrated"])
def test_the_ece_and_target_rate_rises_of_each_row_set_are_those_worked_out_from_the_calibration_table(
    tmp_path, calibration
):
    metrics = run(tmp_path, copy.deepcopy(EXPERIMENT) | calibration)

    table = pd.read_csv(tmp_path / "record" / "calibration_by_decile.csv")
    ece = all_rows_value(metrics, "value", "ece")
    # The file's mean predictions and target rates are each rounded to 3 decimals, so each gap is off by 0.001 at most.
    pd.testing.assert_series_equal(ece, decile_ece(table), check_names=False, rtol=0, atol=0.001)
    rises = all_rows_value(metrics, "value", "target_rate_rises")
    pd.testing.assert_series_equal(rises, decile_target_rate_rises(table).astype(float), check_names=False)


def test_the_new_metrics_of_all_the_rows_are_logged_to_a_run_as_the_other_metrics_are(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"calibrate": True, "thresholds": [0.5]}

    metrics = run(tmp_path, settings)

    logged = all_rows_metrics(metrics)
    for metric in ["accuracy_always_no", "ece", "target_rate_rises", "f1_at_0.5", "accuracy_at_0.5"]:
        for row_set in ["training", "validation", "test"]:
            assert f"{metric}_{row_set}" in logged
    assert not any(name.endswith("_calibrated") for name in logged)


@pytest.mark.parametrize("calibration", [{}, CALIBRATED], ids=["uncalibrated", "calibrated"])
def test_run_experiment_writes_the_importance_of_each_feature_on_the_test_rows_by_the_saved_model(
    tmp_path, calibration
):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"

    run(tmp_path, copy.deepcopy(EXPERIMENT) | calibration, df)

    # The saved model is the calibrated model when calibrate is on, so it is the calibrated model that is shuffled.
    record = tmp_path / "record"
    importance = pd.read_csv(record / "importance.csv")
    model = saved_model(record)

    def score_rows(rows: pd.DataFrame):
        return model_scores(model, record, rows).to_numpy()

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
