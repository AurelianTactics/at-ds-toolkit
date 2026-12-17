"""The key metrics table: the all-rows metrics the owner reads first, one row per metric and one column per row set."""

import math

import pandas as pd

from at_ds_toolkit import pipeline

ALL = "(all rows)"


def metric_rows(row_set: str, values: dict[str, float], segment: str = ALL, level: str = ALL) -> list[dict]:
    """Rows of a metrics table for one row set and one level of a segment: one per metric of values."""
    return [
        {"row_set": row_set, "segment": segment, "level": level, "metric": metric, "value": value, "n": 0}
        for metric, value in values.items()
    ]


def hand_built_metrics() -> pd.DataFrame:
    """A small metrics table, by hand: each row set's all-rows metrics, with the top shares 0.1 and 0.25, then the
    training rows of one level of a segment, whose values the key metrics table must not read."""
    training = {
        "auc": 0.81,
        "gini": 0.62,
        "baseline": 0.3,
        "target_rate_rises": 1,
        "lift_top_0.1": 2.1,
        "capture_rate_top_0.1": 0.21,
        "lift_top_0.25": 1.6,
        "capture_rate_top_0.25": 0.4,
    }
    validation = {
        "auc": 0.72,
        "gini": 0.44,
        "baseline": 0.4,
        "target_rate_rises": 2,
        "lift_top_0.1": math.nan,
        "capture_rate_top_0.1": math.nan,
        "lift_top_0.25": 1.5,
        "capture_rate_top_0.25": 0.375,
    }
    test = {
        "auc": 0.7,
        "gini": 0.4,
        "baseline": 0.2,
        "target_rate_rises": 0,
        "lift_top_0.1": 2.5,
        "capture_rate_top_0.1": 0.25,
        "lift_top_0.25": 1.2,
        "capture_rate_top_0.25": 0.3,
    }
    segment = dict.fromkeys(training, 9.0)
    rows = metric_rows("training", training) + metric_rows("validation", validation) + metric_rows("test", test)
    return pd.DataFrame(rows + metric_rows("training", segment, segment="plan", level="basic"))


def test_key_metrics_table_gives_each_key_metric_of_all_the_rows_by_row_set_test_first():
    key = pipeline.key_metrics_table(hand_built_metrics(), [0.25, 0.1])

    expected = pd.DataFrame(
        {
            "metric": [
                "auc",
                "lift_top_0.25",
                "capture_rate_top_0.25",
                "lift_top_0.1",
                "capture_rate_top_0.1",
                "baseline",
                "target_rate_rises",
            ],
            "test": [0.7, 1.2, 0.3, 2.5, 0.25, 0.2, 0.0],
            "training": [0.81, 1.6, 0.4, 2.1, 0.21, 0.3, 1.0],
            "validation": [0.72, 1.5, 0.375, math.nan, math.nan, 0.4, 2.0],
        }
    )
    pd.testing.assert_frame_equal(key, expected)


def test_a_key_metric_missing_from_the_metrics_table_is_a_missing_value_not_a_row_left_out():
    metrics = hand_built_metrics()
    metrics = metrics[~((metrics["metric"] == "auc") & (metrics["row_set"] == "validation"))]

    key = pipeline.key_metrics_table(metrics, [0.1])

    assert key["metric"].tolist() == ["auc", "lift_top_0.1", "capture_rate_top_0.1", "baseline", "target_rate_rises"]
    assert math.isnan(key.loc[0, "validation"])
    assert key.loc[0, ["test", "training"]].tolist() == [0.7, 0.81]


def test_an_empty_list_of_top_shares_gives_no_top_share_rows():
    key = pipeline.key_metrics_table(hand_built_metrics(), [])

    assert list(key.columns) == ["metric", "test", "training", "validation"]
    assert key["metric"].tolist() == ["auc", "baseline", "target_rate_rises"]
