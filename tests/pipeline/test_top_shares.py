"""The top shares table, the confusion matrix, and the lift and capture rate of each top share in the metrics table.

A top share of n rows asks for ceil(share * n) rows, or 10 if that is more
(or n, when n is below 10). It takes whole tied groups from the top while
they fit, and when that gives fewer than 10 rows (or n), it takes in whole
tied groups until it has them.
"""

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_evaluation import metrics_table
from data.pipeline_evaluation_tables import CONFUSION_MATRIX_COLUMNS, TOP_SHARES_COLUMNS

# The four share columns of the confusion matrix, in its order.
SHARE_COLUMNS = ["true_positives_share", "false_positives_share", "false_negatives_share", "true_negatives_share"]


def one_row_set(predictions: list[float], target: list[int]) -> pd.DataFrame:
    """Scored rows that are all test rows, with these predictions and this 0/1 target, in this order."""
    return pd.DataFrame({"row_set": "test", "target": target, "prediction": predictions})


def descending(count: int, below: float) -> list[float]:
    """count distinct predictions below ``below``, from the highest down, 0.001 apart."""
    return [round(below - 0.001 * (place + 1), 3) for place in range(count)]


def positive_at(places: list[int], count: int) -> list[int]:
    """A 0/1 target of count rows, 1 at each of the places named, counted from 1."""
    return [int(place in places) for place in range(1, count + 1)]


def top_share_row(rows: pd.DataFrame, share: float) -> pd.Series:
    """The top shares table's one row of the test rows, for one top share."""
    table = pipeline.top_shares_table(rows["row_set"], rows["target"], rows["prediction"], [share])
    return table[table["row_set"] == "test"].iloc[0]


# --- top_shares_table ----------------------------------------------------------


def test_an_exact_top_share_holds_its_share_of_the_rows_worked_out_by_hand():
    # 100 rows, 10 positive: baseline 0.1. The top 0.1 asks for ceil(0.1 * 100) = 10 rows, places 1 to 10, of which
    # places 1, 2 and 5 are positive: target rate 0.3, lift 3, capture rate 3 / 10. Their predictions are 0.999 down
    # to 0.990, mean 0.9945. The lift interval is the Wilson interval of 3 of 10 over 0.1: 1.0779 to 6.0323.
    rows = one_row_set(descending(100, below=1.0), positive_at([1, 2, 5, 12, 20, 30, 40, 50, 60, 70], 100))

    table = pipeline.top_shares_table(rows["row_set"], rows["target"], rows["prediction"], [0.1])

    assert list(table.columns) == TOP_SHARES_COLUMNS
    test = table[table["row_set"] == "test"].iloc[0]
    assert (test["top_share"], test["n"], test["n_positive"]) == (0.1, 10, 3)
    assert test["share"] == pytest.approx(0.1)
    assert test["target_rate"] == pytest.approx(0.3)
    assert test["baseline"] == pytest.approx(0.1)
    assert test["lift"] == pytest.approx(3.0)
    assert test["lift_low"] == pytest.approx(1.0779, abs=1e-4)
    assert test["lift_high"] == pytest.approx(6.0323, abs=1e-4)
    assert test["capture_rate"] == pytest.approx(0.3)
    assert test["mean_prediction"] == pytest.approx(0.9945)


def test_a_top_share_that_asks_for_fewer_than_10_rows_is_raised_to_10():
    # The top 0.05 of 100 rows asks for ceil(5) = 5 rows, fewer than 10, so it holds places 1 to 10: an actual share of
    # 0.1. Places 1, 2 and 5 are positive.
    rows = one_row_set(descending(100, below=1.0), positive_at([1, 2, 5, 12, 20, 30, 40, 50, 60, 70], 100))

    test = top_share_row(rows, 0.05)

    assert (test["top_share"], test["n"], test["n_positive"]) == (0.05, 10, 3)
    assert test["share"] == pytest.approx(0.1)


def test_a_top_share_stops_before_a_tied_group_that_does_not_fit():
    # The top 0.1 of 200 rows asks for 20 rows. Places 19 to 21 are one tied group at 0.5, which would end at place
    # 21, so it is left out whole: the top share holds places 1 to 18, an actual share of 0.09. 18 is at least 10, so
    # nothing is taken in. Places 1 and 19 are positive: 1 of the 18 rows.
    predictions = descending(18, below=1.0) + [0.5] * 3 + descending(179, below=0.5)
    rows = one_row_set(predictions, positive_at([1, 19, 100], 200))

    test = top_share_row(rows, 0.1)

    assert (test["n"], test["n_positive"]) == (18, 1)
    assert test["share"] == pytest.approx(0.09)


def test_a_top_share_left_with_fewer_than_10_rows_by_a_tie_takes_in_the_whole_tied_group():
    # The top 0.1 of 100 rows asks for 10 rows. Places 9 to 12 are one tied group at 0.5, so the groups that fit end at
    # place 8: fewer than 10 rows. It then takes in the tied group whole: places 1 to 12, an actual share of 0.12.
    predictions = descending(8, below=1.0) + [0.5] * 4 + descending(88, below=0.5)
    rows = one_row_set(predictions, positive_at([1, 9, 12, 50], 100))

    test = top_share_row(rows, 0.1)

    assert (test["n"], test["n_positive"]) == (12, 3)
    assert test["share"] == pytest.approx(0.12)


def test_a_top_share_of_a_row_set_of_fewer_than_10_rows_holds_all_its_rows():
    # 6 rows: the top 0.25 asks for ceil(1.5) = 2 rows, raised to the 6 rows of the row set. 2 of them are positive,
    # so the target rate is the baseline, the lift 1 and the capture rate 1.
    rows = one_row_set([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], [1, 0, 0, 1, 0, 0])

    test = top_share_row(rows, 0.25)

    assert (test["n"], test["n_positive"], test["share"]) == (6, 2, 1.0)
    assert test["lift"] == pytest.approx(1.0)
    assert test["capture_rate"] == pytest.approx(1.0)


def test_a_floating_point_error_in_the_share_times_the_rows_never_adds_a_row():
    # 0.07 * 200 is 14.000000000000002 in floating point, whose ceil would be 15. The top 0.07 holds 14 rows.
    rows = one_row_set(descending(200, below=1.0), positive_at([1], 200))

    assert top_share_row(rows, 0.07)["n"] == 14


def test_with_100_rows_or_more_and_no_ties_the_top_10_percent_and_decile_1_hold_the_same_rows():
    rows = one_row_set(descending(137, below=1.0), positive_at([1, 3, 8, 13, 14, 40, 41, 90, 120], 137))

    test = top_share_row(rows, 0.1)
    decile_1 = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"]).iloc[0]

    # ceil(13.7) = 14 rows, and (14 - 1) * 10 // 137 + 1 = 1 while (15 - 1) * 10 // 137 + 1 = 2.
    assert (test["n"], test["n_positive"]) == (decile_1["n"], decile_1["n_positive"]) == (14, 5)
    for column in ["share", "target_rate", "lift", "lift_low", "lift_high", "capture_rate"]:
        assert test[column] == pytest.approx(decile_1[column])


def test_the_top_shares_table_gives_each_row_set_and_top_share_in_order_and_the_row_order_changes_nothing():
    scored = pd.DataFrame(
        {
            "row_set": ["training"] * 30 + ["validation"] * 12 + ["test"] * 12,
            "target": positive_at([1, 4, 20], 30) + positive_at([2, 3], 12) + [0] * 12,
            "prediction": descending(30, below=1.0) + [0.7, 0.7, 0.7] + descending(9, below=0.7) + [0.3] * 12,
        }
    )
    shuffled = scored.sample(frac=1, random_state=0)

    table = pipeline.top_shares_table(scored["row_set"], scored["target"], scored["prediction"], [0.25, 0.01])
    reordered = pipeline.top_shares_table(shuffled["row_set"], shuffled["target"], shuffled["prediction"], [0.25, 0.01])

    assert table[["row_set", "top_share", "n"]].values.tolist() == [
        ["test", 0.25, 12],
        ["test", 0.01, 12],
        ["training", 0.25, 10],
        ["training", 0.01, 10],
        ["validation", 0.25, 10],
        ["validation", 0.01, 10],
    ]
    pd.testing.assert_frame_equal(reordered, table, check_exact=True)
    # The training rows: 3 positive of 30, a baseline of 0.1; the validation rows: 2 of 12, 1/6; on every row of each.
    baselines = set(table[["row_set", "baseline"]].itertuples(index=False, name=None))
    assert baselines == {("training", 3 / 30), ("validation", 2 / 12), ("test", 0.0)}
    # The test rows hold no positive row: a baseline of 0, and their lifts, lift interval and capture rate missing.
    test = table[table["row_set"] == "test"]
    assert test[["lift", "lift_low", "lift_high", "capture_rate"]].isna().all().all()


def test_an_empty_list_of_top_shares_gives_a_table_with_no_rows():
    rows = one_row_set(descending(20, below=1.0), positive_at([1], 20))

    table = pipeline.top_shares_table(rows["row_set"], rows["target"], rows["prediction"], [])

    assert list(table.columns) == TOP_SHARES_COLUMNS
    assert table.empty


# --- confusion_matrix_table ----------------------------------------------------


def test_the_confusion_matrix_gives_the_four_counts_at_each_threshold_then_each_top_share_worked_out_by_hand():
    # 20 rows, predictions 0.95 down to 0.00, 0.05 apart; places 1, 2, 4, 7 and 15 are positive.
    # At the threshold 0.9: places 1 and 2 are worked, both positive: 2 true positives, 0 false positives, 3 positive
    # rows missed and 15 other rows left alone.
    # At the threshold 0.5: places 1 to 10 are worked, 4 of them positive: 4, 6, 1 and 9.
    # The top 0.25 asks for 5 rows, raised to 10, so it is places 1 to 10 too. The top 0.6 is places 1 to 12: 4, 8, 1, 7.
    rows = one_row_set([round(0.95 - 0.05 * place, 2) for place in range(20)], positive_at([1, 2, 4, 7, 15], 20))

    table = pipeline.confusion_matrix_table(
        rows["row_set"], rows["target"], rows["prediction"], [0.9, 0.5], [0.25, 0.6]
    )

    assert list(table.columns) == CONFUSION_MATRIX_COLUMNS
    assert table[CONFUSION_MATRIX_COLUMNS[1:8]].values.tolist() == [
        ["threshold", 0.9, 20, 2, 0, 3, 15],
        ["threshold", 0.5, 20, 4, 6, 1, 9],
        ["top share", 0.25, 20, 4, 6, 1, 9],
        ["top share", 0.6, 20, 4, 8, 1, 7],
    ]
    assert table["row_set"].unique().tolist() == ["test"]


def test_the_confusion_matrix_gives_the_share_of_the_rows_in_each_of_its_four_cells_worked_out_by_hand():
    # The rows of the test above: each count over the 20 rows. At the threshold 0.9, 2, 0, 3 and 15 rows: 0.1, 0, 0.15
    # and 0.75. At the threshold 0.5 and the top 0.25, 4, 6, 1 and 9: 0.2, 0.3, 0.05, 0.45. At the top 0.6, 4, 8, 1, 7:
    # 0.2, 0.4, 0.05, 0.35.
    rows = one_row_set([round(0.95 - 0.05 * place, 2) for place in range(20)], positive_at([1, 2, 4, 7, 15], 20))

    table = pipeline.confusion_matrix_table(
        rows["row_set"], rows["target"], rows["prediction"], [0.9, 0.5], [0.25, 0.6]
    )

    shares = table[SHARE_COLUMNS]
    assert shares.values.ravel().tolist() == pytest.approx(
        [0.1, 0.0, 0.15, 0.75] + [0.2, 0.3, 0.05, 0.45] + [0.2, 0.3, 0.05, 0.45] + [0.2, 0.4, 0.05, 0.35]
    )
    assert shares.sum(axis="columns").tolist() == pytest.approx([1.0] * 4)


def test_a_row_set_with_no_positive_rows_has_confusion_matrix_shares_of_its_false_positives_and_true_negatives():
    # 20 rows, none positive. At the threshold 0.5, places 1 to 10 are worked: 10 false positives and 10 true
    # negatives, shares 0.5 and 0.5. The top 0.25 asks for 5 rows, raised to 10: the same.
    rows = one_row_set([round(0.95 - 0.05 * place, 2) for place in range(20)], [0] * 20)

    table = pipeline.confusion_matrix_table(rows["row_set"], rows["target"], rows["prediction"], [0.5], [0.25])

    assert table[SHARE_COLUMNS].values.ravel().tolist() == pytest.approx([0.0, 0.5, 0.0, 0.5] * 2)


def test_the_four_counts_add_up_to_the_rows_of_every_row_set_at_every_cut():
    scored = pd.DataFrame(
        {
            "row_set": ["training"] * 30 + ["validation"] * 12 + ["test"] * 15,
            "target": positive_at([1, 4, 20], 30) + positive_at([2, 3], 12) + positive_at([15], 15),
            "prediction": descending(30, below=1.0) + [0.7, 0.7, 0.7] + descending(9, below=0.7) + [0.3] * 15,
        }
    )

    table = pipeline.confusion_matrix_table(scored["row_set"], scored["target"], scored["prediction"], [0.5], [0.1])

    assert table["row_set"].tolist() == ["test", "test", "training", "training", "validation", "validation"]
    counts = table[["true_positives", "false_positives", "false_negatives", "true_negatives"]].sum(axis="columns")
    assert counts.tolist() == table["n"].tolist() == [15, 15, 30, 30, 12, 12]


# --- the metrics table -----------------------------------------------------------


def scored_for_metrics() -> pd.DataFrame:
    """Training rows with an exact top 0.1, validation rows whose top 0.1 a tie widens, and test rows fewer than 10.

    Training: 100 rows, 10 positive, the top 0.1 is places 1 to 10, 3 of them positive: lift 3, capture rate 0.3.
    Validation: 100 rows, places 9 to 12 tied, so the top 0.1 holds 12 rows, more than the 10 it asks for.
    Test: 6 rows, so the top 0.1 holds all 6, more than the ceil(0.6) = 1 it asks for.
    """
    return pd.DataFrame(
        {
            "row_set": ["training"] * 100 + ["validation"] * 100 + ["test"] * 6,
            "target": positive_at([1, 2, 5, 12, 20, 30, 40, 50, 60, 70], 100)
            + positive_at([1, 9, 12, 50], 100)
            + [1, 0, 0, 1, 0, 0],
            "prediction": descending(100, below=1.0)
            + descending(8, below=1.0)
            + [0.5] * 4
            + descending(88, below=0.5)
            + [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "plan": (["basic", "pro"] * 103),
        }
    )


def all_rows_values(metrics: pd.DataFrame, metric: str) -> dict:
    """Each row set's value of one metric on all its rows."""
    is_all = (metrics["segment"] == "(all rows)") & (metrics["metric"] == metric)
    return metrics[is_all].set_index("row_set")["value"].to_dict()


def test_metric_names_end_with_the_lift_and_capture_rate_at_each_top_share():
    names = pipeline.evaluation.metric_names([0.5], [0.1, 0.25])

    assert names[-4:] == ["lift_top_0.1", "capture_rate_top_0.1", "lift_top_0.25", "capture_rate_top_0.25"]
    assert names[:-4] == pipeline.evaluation.metric_names([0.5], [])


def test_the_metrics_table_gives_the_lift_and_capture_rate_at_a_top_share_missing_where_it_was_widened():
    scored = scored_for_metrics()

    metrics = metrics_table(scored["row_set"], scored["target"], scored["prediction"], top_shares=[0.1])

    lift, capture_rate = all_rows_values(metrics, "lift_top_0.1"), all_rows_values(metrics, "capture_rate_top_0.1")
    assert lift["training"] == pytest.approx(3.0)
    assert capture_rate["training"] == pytest.approx(0.3)
    for row_set in ["validation", "test"]:
        assert pd.isna(lift[row_set]) and pd.isna(capture_rate[row_set])


def test_the_top_share_metrics_are_given_for_each_level_of_a_segment():
    scored = scored_for_metrics()

    metrics = metrics_table(
        scored["row_set"],
        scored["target"],
        scored["prediction"],
        segments=scored[["plan"]],
        min_rows=1,
        top_shares=[0.1],
    )

    for _, group in metrics.groupby(["row_set", "level"], sort=False):
        assert group["metric"].tolist()[-2:] == ["lift_top_0.1", "capture_rate_top_0.1"]
    # The basic plan's training rows are the 50 at odd places: their top 0.1 asks for 5 rows and is raised to 10, more
    # than it asks for, so its two metrics are missing.
    basic = metrics[(metrics["level"] == "basic") & (metrics["row_set"] == "training")].set_index("metric")["value"]
    assert basic[["lift_top_0.1", "capture_rate_top_0.1"]].isna().all()
