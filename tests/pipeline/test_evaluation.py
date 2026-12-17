"""The long metrics table has a row per row set, segment and metric, with the row count and the count of the positive class."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from at_ds_toolkit.pipeline import evaluation

from data.pipeline_evaluation import (
    METRIC_NAMES,
    PLAN_COUNTS,
    SCORED,
    TIED,
    TIED_AT_THRESHOLDS,
    TIED_METRICS,
    TRAINING,
    TRAINING_AT_THRESHOLDS,
    TRAINING_BASIC,
    TRAINING_PRO,
    VALIDATION,
    VALIDATION_AT_THRESHOLDS,
    VALIDATION_CALIBRATED_TO_HALF,
    expected_metrics,
    metric_rows,
    metrics_table,
)


def test_metrics_table_gives_each_metric_of_each_row_set_worked_out_by_hand():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"])

    pd.testing.assert_frame_equal(metrics, expected_metrics())


def test_metrics_table_reads_the_rows_by_their_index_not_their_place():
    scored = pd.DataFrame(SCORED, index=range(100, 109))
    prediction = scored["prediction"].iloc[::-1]

    metrics = metrics_table(scored["row_set"], scored["target"], prediction)

    pd.testing.assert_frame_equal(metrics, expected_metrics())


def test_metrics_table_adds_precision_and_recall_at_each_threshold_named():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"], thresholds=[0.35, 0.5])

    missing = dict.fromkeys([*METRIC_NAMES, *TRAINING_AT_THRESHOLDS], math.nan)
    expected = pd.concat(
        [
            metric_rows("training", "(all rows)", "(all rows)", TRAINING | TRAINING_AT_THRESHOLDS, 4, 2),
            metric_rows("validation", "(all rows)", "(all rows)", VALIDATION | VALIDATION_AT_THRESHOLDS, 3, 2),
            metric_rows("test", "(all rows)", "(all rows)", missing, 2, 0),
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(metrics, expected)


def test_metrics_table_gives_missing_precision_when_no_row_is_at_or_above_the_threshold():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"], thresholds=[0.95])

    training = metrics[metrics["row_set"] == "training"].set_index("metric")["value"]
    assert math.isnan(training["precision_at_0.95"])
    assert training["recall_at_0.95"] == 0.0


def test_metrics_table_gives_the_metrics_of_deciles_worked_out_by_hand_with_deciles_left_empty_by_ties():
    tied = pd.DataFrame(TIED)

    metrics = metrics_table(tied["row_set"], tied["target"], tied["prediction"])

    test = metrics[metrics["row_set"] == "test"].set_index("metric")["value"]
    assert test[list(TIED_METRICS)].to_dict() == pytest.approx(TIED_METRICS)


def test_metrics_table_gives_f1_and_accuracy_at_each_threshold_worked_out_by_hand_with_f1_0_where_no_row_reaches_it():
    tied = pd.DataFrame(TIED)

    metrics = metrics_table(tied["row_set"], tied["target"], tied["prediction"], thresholds=[0.5, 0.55, 0.95])

    test = metrics[metrics["row_set"] == "test"].set_index("metric")["value"]
    assert test[list(TIED_AT_THRESHOLDS)].to_dict() == pytest.approx(TIED_AT_THRESHOLDS)
    assert math.isnan(test["precision_at_0.95"])


def test_metrics_table_gives_f1_and_accuracy_at_each_threshold_as_scikit_learn_does():
    rng = np.random.default_rng(7)
    rows = pd.DataFrame(
        {
            "row_set": rng.choice(["training", "validation", "test"], 300),
            "target": rng.integers(0, 2, 300),
            "prediction": rng.random(300).round(2),
        }
    )
    thresholds = [0.1, 0.25, 0.5, 0.73, 0.9]

    metrics = metrics_table(rows["row_set"], rows["target"], rows["prediction"], thresholds=thresholds)

    for row_set in ["training", "validation", "test"]:
        in_set = rows[rows["row_set"] == row_set]
        values = metrics[metrics["row_set"] == row_set].set_index("metric")["value"]
        for threshold in thresholds:
            predicted = (in_set["prediction"] >= threshold).astype(int)
            assert values[f"f1_at_{threshold}"] == pytest.approx(
                f1_score(in_set["target"], predicted, average="binary")
            )
            assert values[f"accuracy_at_{threshold}"] == pytest.approx(accuracy_score(in_set["target"], predicted))


def test_metrics_table_repeats_every_metric_for_each_level_of_a_segment_in_each_row_set():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(
        scored["row_set"], scored["target"], scored["prediction"], segments=scored[["plan"]], min_rows=2
    )

    plan = metrics[metrics["segment"] == "plan"]
    counts = plan[["row_set", "level", "n", "n_positive"]].drop_duplicates()
    assert list(counts.itertuples(index=False, name=None)) == PLAN_COUNTS
    for _, level_rows in plan.groupby(["row_set", "level"], sort=False):
        assert level_rows["metric"].tolist() == METRIC_NAMES
    expected = pd.concat(
        [
            metric_rows("training", "plan", "basic", TRAINING_BASIC, 2, 1),
            metric_rows("training", "plan", "pro", TRAINING_PRO, 2, 1),
        ],
        ignore_index=True,
    )
    training = plan[(plan["row_set"] == "training") & (plan["level"] != "(missing)")]
    pd.testing.assert_frame_equal(training.reset_index(drop=True), expected)
    # Every other level of the plan segment holds a single class or no rows.
    assert plan.loc[~plan.index.isin(training.index), "value"].isna().all()


def test_metrics_table_gives_each_row_set_its_all_rows_metrics_before_its_segments():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(
        scored["row_set"], scored["target"], scored["prediction"], segments=scored[["plan"]], min_rows=2
    )

    without_segments = metrics[metrics["segment"] == "(all rows)"].reset_index(drop=True)
    pd.testing.assert_frame_equal(without_segments, expected_metrics())
    blocks = metrics[["row_set", "segment"]].drop_duplicates()
    assert list(blocks.itertuples(index=False, name=None)) == [
        (row_set, segment) for row_set in ["training", "validation", "test"] for segment in ["(all rows)", "plan"]
    ]


def test_metrics_table_gives_missing_metrics_to_a_level_with_fewer_rows_than_the_minimum():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(
        scored["row_set"], scored["target"], scored["prediction"], segments=scored[["plan"]], min_rows=3
    )

    plan = metrics[metrics["segment"] == "plan"]
    assert plan["value"].isna().all()
    # The row counts are still shown, and the minimum does not apply to all the rows of a row set.
    n_metrics = len(METRIC_NAMES)
    assert plan.loc[plan["row_set"] == "training", "n"].tolist() == [2] * n_metrics + [2] * n_metrics + [0] * n_metrics
    all_rows = metrics[metrics["segment"] == "(all rows)"].reset_index(drop=True)
    pd.testing.assert_frame_equal(all_rows, expected_metrics())


def test_metrics_table_gives_missing_metrics_at_thresholds_to_a_level_below_the_minimum_or_of_a_single_class():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(
        scored["row_set"],
        scored["target"],
        scored["prediction"],
        thresholds=[0.5],
        segments=scored[["plan"]],
        min_rows=3,
    )

    at_threshold = metrics[metrics["metric"].isin(["f1_at_0.5", "accuracy_at_0.5"])]
    # Every level of the plan segment holds 2 rows or fewer, and the test rows hold a single class.
    assert at_threshold.loc[at_threshold["segment"] == "plan", "value"].isna().all()
    assert at_threshold.loc[at_threshold["row_set"] == "test", "value"].isna().all()
    all_rows = at_threshold[(at_threshold["segment"] == "(all rows)") & (at_threshold["row_set"] != "test")]
    assert all_rows["value"].tolist() == pytest.approx([2 / 3, 0.75, 1.0, 1.0])


def test_metrics_table_buckets_a_numeric_segment_learned_from_all_the_rows_of_every_row_set():
    # Ages 0 to 39: the training rows hold 0 to 19, the validation rows 20 to 29 and the test rows 30 to 39.
    rows = pd.DataFrame(
        {
            "row_set": ["training"] * 20 + ["validation"] * 10 + ["test"] * 10,
            "target": [0, 1] * 20,
            "prediction": [0.5] * 40,
            "age": range(40),
        }
    )

    metrics = metrics_table(rows["row_set"], rows["target"], rows["prediction"], segments=rows[["age"]])

    # The 10 equal-frequency buckets of all 40 ages hold 4 ages each, the same in every row set.
    buckets = ["(-0.001, 3.9]", "(3.9, 7.8]", "(7.8, 11.7]", "(11.7, 15.6]", "(15.6, 19.5]"]
    buckets += ["(19.5, 23.4]", "(23.4, 27.3]", "(27.3, 31.2]", "(31.2, 35.1]", "(35.1, 39.0]"]
    counts = metrics[(metrics["segment"] == "age") & (metrics["metric"] == "auc")]
    for row_set, n in [
        ("training", [4, 4, 4, 4, 4, 0, 0, 0, 0, 0]),
        ("validation", [0, 0, 0, 0, 0, 4, 4, 2, 0, 0]),
        ("test", [0, 0, 0, 0, 0, 0, 0, 2, 4, 4]),
    ]:
        in_set = counts[counts["row_set"] == row_set]
        assert in_set["level"].tolist() == buckets
        assert in_set["n"].tolist() == n


# --- before and after calibration ---------------------------------------------


def test_metrics_table_says_its_metrics_are_of_the_predictions_before_calibration():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"])

    assert metrics.columns.tolist() == [
        "row_set",
        "segment",
        "level",
        "calibration",
        "metric",
        "value",
        "n",
        "n_positive",
    ]
    assert set(metrics["calibration"]) == {"before"}


def test_metrics_table_gives_the_metrics_after_calibration_below_those_before_it():
    scored = pd.DataFrame(SCORED)
    calibrated = scored["prediction"].where(scored["row_set"] != "validation", 0.5)

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"], calibrated=calibrated)

    before = metrics.iloc[: len(metrics) // 2].reset_index(drop=True)
    after = metrics.iloc[len(metrics) // 2 :].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, expected_metrics())
    expected_after = expected_metrics("after")
    is_validation = expected_after["row_set"] == "validation"
    expected_after.loc[is_validation, "value"] = list(VALIDATION_CALIBRATED_TO_HALF.values())
    pd.testing.assert_frame_equal(after, expected_after)


def test_metrics_table_repeats_each_segment_after_calibration_with_the_same_levels():
    scored = pd.DataFrame(SCORED)

    metrics = metrics_table(
        scored["row_set"],
        scored["target"],
        scored["prediction"],
        segments=scored[["plan"]],
        min_rows=2,
        calibrated=scored["prediction"],
    )

    before, after = metrics[metrics["calibration"] == "before"], metrics[metrics["calibration"] == "after"]
    columns = ["row_set", "segment", "level", "metric", "value", "n", "n_positive"]
    pd.testing.assert_frame_equal(after[columns].reset_index(drop=True), before[columns].reset_index(drop=True))


# --- the metrics' names and directions ---------------------------------------


def test_a_threshold_metric_is_named_by_the_metric_then_at_then_the_threshold_as_written():
    assert evaluation.threshold_metric_name("precision", 0.5) == "precision_at_0.5"
    assert evaluation.threshold_metric_name("f1", 0.25) == "f1_at_0.25"


def test_a_top_share_metric_is_named_by_the_metric_then_top_then_the_share_as_written():
    assert evaluation.top_share_metric_name("lift", 0.1) == "lift_top_0.1"
    assert evaluation.top_share_metric_name("capture_rate", 0.01) == "capture_rate_top_0.01"


def test_metric_names_give_the_base_metrics_then_four_at_each_threshold_then_two_at_each_top_share():
    names = evaluation.metric_names([0.3, 0.5], [0.05])

    assert names == [
        *METRIC_NAMES,
        "precision_at_0.3",
        "recall_at_0.3",
        "f1_at_0.3",
        "accuracy_at_0.3",
        "precision_at_0.5",
        "recall_at_0.5",
        "f1_at_0.5",
        "accuracy_at_0.5",
        "lift_top_0.05",
        "capture_rate_top_0.05",
    ]


def test_the_metrics_table_fills_exactly_the_metric_names_for_each_row_set_segment_level_and_calibration():
    scored = pd.DataFrame(SCORED)
    thresholds, top_shares = [0.35, 0.5], [0.1, 0.25]

    metrics = metrics_table(
        scored["row_set"],
        scored["target"],
        scored["prediction"],
        thresholds=thresholds,
        segments=scored[["plan"]],
        min_rows=2,
        calibrated=scored["prediction"],
        top_shares=top_shares,
    )

    names = evaluation.metric_names(thresholds, top_shares)
    groups = metrics.groupby(["row_set", "segment", "level", "calibration"], sort=False)["metric"]
    assert all(group.tolist() == names for _, group in groups)


def test_each_base_metric_is_higher_or_lower_is_better_or_has_no_direction():
    assert evaluation.METRIC_DIRECTIONS == {
        "auc": "higher",
        "gini": "higher",
        "ks": "higher",
        "log_loss": "lower",
        "brier_score": "lower",
        "average_precision": "higher",
        "baseline": None,
        "mean_prediction": None,
        "accuracy_always_no": None,
        "ece": "lower",
        "target_rate_rises": "lower",
    }


def test_every_threshold_metric_and_every_top_share_metric_is_higher_is_better():
    assert evaluation.THRESHOLD_METRIC_DIRECTIONS == {
        "precision": "higher",
        "recall": "higher",
        "f1": "higher",
        "accuracy": "higher",
    }
    assert evaluation.TOP_SHARE_METRIC_DIRECTIONS == {"lift": "higher", "capture_rate": "higher"}


@pytest.mark.parametrize(
    ("name", "direction"),
    [
        ("auc", "higher"),
        ("log_loss", "lower"),
        ("target_rate_rises", "lower"),
        ("baseline", None),
        ("accuracy_always_no", None),
        ("accuracy_at_0.5", "higher"),
        ("f1_at_0.25", "higher"),
        ("lift_top_0.1", "higher"),
        ("capture_rate_top_0.01", "higher"),
        ("no_such_metric", None),
    ],
)
def test_the_direction_of_a_metric_name_is_its_base_metrics_or_its_familys(name, direction):
    assert evaluation.metric_direction(name) == direction


def test_metric_value_gives_one_base_metric_of_the_predictions_worked_out_by_hand():
    scored = pd.DataFrame(SCORED)
    training = scored[scored["row_set"] == "training"]

    for metric in ["auc", "log_loss", "target_rate_rises"]:
        assert evaluation.metric_value(metric, training["target"], training["prediction"]) == pytest.approx(
            TRAINING[metric]
        )


def test_metric_value_is_missing_unless_the_rows_hold_both_classes():
    scored = pd.DataFrame(SCORED)
    test = scored[scored["row_set"] == "test"]

    assert math.isnan(evaluation.metric_value("auc", test["target"], test["prediction"]))
