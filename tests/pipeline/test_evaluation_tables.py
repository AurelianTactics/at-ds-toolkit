"""The lift and calibration tables by decile of the prediction, and the importance table, for every algorithm."""

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_evaluation_tables import (
    LIFT_COLUMNS,
    SCORED_DECILES,
    expected_calibration_table,
    expected_lift_table,
    importance_rows,
    score_by_signal,
)

# The features of importance_rows(), in their order.
FEATURES = ["ignored", "signal", "constant"]


def one_row_set(predictions: list[float], target: list[int]) -> pd.DataFrame:
    """Scored rows that are all test rows, with these predictions and this 0/1 target, in this order."""
    return pd.DataFrame({"row_set": "test", "target": target, "prediction": predictions})


def descending(count: int, below: float) -> list[float]:
    """count distinct predictions below ``below``, from the highest down, 0.01 apart."""
    return [round(below - 0.01 * (place + 1), 2) for place in range(count)]


# --- lift_table ----------------------------------------------------------------


def test_lift_table_gives_each_deciles_rows_target_rate_and_lift_worked_out_by_hand():
    scored = pd.DataFrame(SCORED_DECILES)

    lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])

    assert list(lift.columns) == LIFT_COLUMNS
    pd.testing.assert_frame_equal(lift[expected_lift_table().columns], expected_lift_table())


def test_lift_table_reads_the_rows_by_their_index():
    scored = pd.DataFrame(SCORED_DECILES, index=range(100, 135))
    target = scored["target"].iloc[::-1]

    lift = pipeline.lift_table(scored["row_set"], target, scored["prediction"])

    pd.testing.assert_frame_equal(lift[expected_lift_table().columns], expected_lift_table())


def test_lift_table_gives_each_deciles_share_interval_and_cumulative_columns_worked_out_by_hand():
    scored = pd.DataFrame(SCORED_DECILES)

    lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])

    # The validation rows: 5 rows, one each in deciles 1, 3, 5, 7 and 9, with target 1, 0, 1, 0, 0; baseline 0.4.
    validation = lift[lift["row_set"] == "validation"]
    assert validation["share"].tolist() == pytest.approx([0.2] * 5)
    assert validation["cumulative_n"].tolist() == [1, 2, 3, 4, 5]
    assert validation["cumulative_share"].tolist() == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert validation["cumulative_n_positive"].tolist() == [1, 1, 2, 2, 2]
    assert validation["cumulative_target_rate"].tolist() == pytest.approx([1, 1 / 2, 2 / 3, 2 / 4, 2 / 5])
    # The cumulative target rate over 0.4.
    assert validation["cumulative_lift"].tolist() == pytest.approx([2.5, 1.25, 5 / 3, 1.25, 1.0])
    # Of the 2 positive rows, the share reached down to each decile.
    assert validation["capture_rate"].tolist() == pytest.approx([0.5, 0.5, 1.0, 1.0, 1.0])
    # Wilson, z = 1.96: 1 positive of 1 row gives 1 / 4.8416 = 0.20654 to 1; 0 of 1 gives 0 to 3.8416 / 4.8416 = 0.79346.
    # Each end over 0.4.
    assert validation["lift_low"].tolist() == pytest.approx([0.51636, 0, 0.51636, 0, 0], abs=1e-5)
    assert validation["lift_high"].tolist() == pytest.approx([2.5, 1.98364, 2.5, 1.98364, 1.98364], abs=1e-5)


def test_lift_table_gives_each_row_sets_baseline_on_every_row_and_each_lift_is_the_target_rate_over_it():
    scored = pd.DataFrame(SCORED_DECILES)

    lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])

    # Training: 6 positive of 20 rows; validation: 2 of 5; test: 2 of 10. One baseline on every row of a row set.
    baselines = set(lift[["row_set", "baseline"]].itertuples(index=False, name=None))
    assert baselines == {("training", 0.3), ("validation", 0.4), ("test", 0.2)}
    assert lift["lift"].tolist() == pytest.approx((lift["target_rate"] / lift["baseline"]).tolist())


def test_the_last_decile_of_every_row_set_reaches_all_its_rows_and_positive_rows():
    scored = pd.DataFrame(SCORED_DECILES)

    lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])

    last = lift.groupby("row_set", sort=False).tail(1).set_index("row_set")
    assert last["cumulative_n"].to_dict() == {"training": 20, "validation": 5, "test": 10}
    assert last["cumulative_n_positive"].to_dict() == {"training": 6, "validation": 2, "test": 2}
    assert last["cumulative_share"].tolist() == pytest.approx([1, 1, 1])
    assert last["capture_rate"].tolist() == pytest.approx([1, 1, 1])
    assert last["cumulative_lift"].tolist() == pytest.approx([1, 1, 1])


def test_a_row_set_with_no_positive_rows_has_its_lift_interval_and_capture_rate_missing_and_raises_nothing():
    rows = one_row_set(descending(20, below=1.0), [0] * 20)

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    for column in ["lift", "lift_low", "lift_high", "cumulative_lift", "capture_rate"]:
        assert lift[column].isna().all()
    assert lift["target_rate"].tolist() == [0.0] * 10
    assert lift["baseline"].tolist() == [0.0] * 10


def test_putting_the_rows_in_another_order_changes_nothing_in_the_lift_and_calibration_tables_ties_included():
    # The test rows of SCORED_DECILES are all tied, with their positive rows first and last.
    scored = pd.DataFrame(SCORED_DECILES)
    expected_lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])
    expected_calibration = pipeline.calibration_table(scored["row_set"], scored["target"], scored["prediction"])
    shuffled = scored.sample(frac=1, random_state=0)

    for rows in [shuffled, shuffled.iloc[::-1]]:
        lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])
        calibration = pipeline.calibration_table(rows["row_set"], rows["target"], rows["prediction"])

        pd.testing.assert_frame_equal(lift, expected_lift, check_exact=True)
        pd.testing.assert_frame_equal(calibration, expected_calibration, check_exact=True)


def test_the_lift_interval_is_the_wilson_interval_of_the_target_rate_over_the_baseline_worked_out_by_hand():
    # 100 rows with 10 positive: baseline 0.1. Decile 1 is the 10 highest predictions, 3 of them positive: target
    # rate 0.3, lift 3. The 95% Wilson interval of k = 3 positive in n = 10 rows, with z = 1.96 (z ** 2 = 3.8416):
    #   (k + z ** 2 / 2 -/+ z * sqrt(k * (n - k) / n + z ** 2 / 4)) / (n + z ** 2)
    #   = (3 + 1.9208 -/+ 1.96 * sqrt(2.1 + 0.9604)) / 13.8416
    #   = (4.9208 -/+ 1.96 * 1.74940) / 13.8416 = (4.9208 -/+ 3.42882) / 13.8416
    #   = 1.49198 / 13.8416 = 0.10779 and 8.34962 / 13.8416 = 0.60323.
    # Over the baseline 0.1: the lift interval of decile 1 is 1.0779 to 6.0323.
    positive_places = [1, 4, 7, 15, 25, 35, 45, 55, 65, 75]
    rows = one_row_set(descending(100, below=1.0), [int(place in positive_places) for place in range(1, 101)])

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    decile_1 = lift.iloc[0]
    assert (decile_1["decile"], decile_1["n"], decile_1["n_positive"]) == (1, 10, 3)
    assert decile_1["lift"] == pytest.approx(3.0)
    assert decile_1["lift_low"] == pytest.approx(1.0779, abs=1e-4)
    assert decile_1["lift_high"] == pytest.approx(6.0323, abs=1e-4)


# --- deciles and ties ------------------------------------------------------------


def test_a_tied_group_across_the_edge_of_decile_1_goes_whole_into_decile_2():
    # 20 rows, so decile 1 is places 1 and 2. The three rows at 0.9 take places 2 to 4, and a tied group takes the
    # place of its last row, 4: (4 - 1) * 10 // 20 + 1 = 2. Decile 1 keeps only the row at 1.0.
    rows = one_row_set([1.0, 0.9, 0.9, 0.9] + descending(16, below=0.9), [1, 1, 0, 0] + [0] * 16)

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    assert lift["decile"].tolist()[:2] == [1, 2]
    assert lift["n"].tolist()[:2] == [1, 3]
    assert lift["n_positive"].tolist()[:2] == [1, 1]


def test_a_tied_group_that_fills_decile_1_and_more_leaves_decile_1_with_no_row():
    # 20 rows. The three rows at 0.9 take place 3: (3 - 1) * 10 // 20 + 1 = 2, and the row at place 4 is in decile 2
    # too, so decile 2 holds 4 rows and decile 1 none, as in the calibration table.
    rows = one_row_set([0.9, 0.9, 0.9] + descending(17, below=0.9), [1, 0, 1] + [0] * 17)

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])
    calibration = pipeline.calibration_table(rows["row_set"], rows["target"], rows["prediction"])

    assert lift["decile"].tolist() == list(range(2, 11))
    assert lift["n"].tolist() == [4, 2, 2, 2, 2, 2, 2, 2, 2]
    assert lift["n_positive"].tolist()[0] == 2
    assert calibration["decile"].tolist() == list(range(2, 11))
    assert calibration["n"].tolist() == lift["n"].tolist()


def test_a_row_set_whose_rows_are_all_tied_is_all_in_decile_10_with_a_lift_of_1():
    # 12 rows all take place 12: (12 - 1) * 10 // 12 + 1 = 110 // 12 + 1 = 9 + 1 = 10.
    rows = one_row_set([0.4] * 12, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1])

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    assert lift[["decile", "n", "n_positive"]].values.tolist() == [[10, 12, 3]]
    assert lift["lift"].tolist() == [1.0]


def test_with_no_tied_predictions_the_deciles_differ_in_size_by_at_most_one_row():
    # 25 rows: places 1-3 are in decile 1 ((3 - 1) * 10 // 25 = 0), places 4-5 in decile 2, 6-8 in 3, and so on.
    rows = one_row_set(descending(25, below=1.0), [0] * 24 + [1])

    lift = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"])

    assert lift["n"].tolist() == [3, 2] * 5


# --- calibration_table -----------------------------------------------------------


def test_calibration_table_gives_each_deciles_mean_prediction_and_target_rate_worked_out_by_hand():
    scored = pd.DataFrame(SCORED_DECILES)

    calibration = pipeline.calibration_table(scored["row_set"], scored["target"], scored["prediction"])

    pd.testing.assert_frame_equal(calibration, expected_calibration_table())


def test_calibration_table_reads_the_rows_by_their_index_not_their_place():
    scored = pd.DataFrame(SCORED_DECILES, index=range(100, 135))
    prediction = scored["prediction"].iloc[::-1]

    calibration = pipeline.calibration_table(scored["row_set"], scored["target"], prediction)

    pd.testing.assert_frame_equal(calibration, expected_calibration_table())


# --- importance_table -------------------------------------------------------------


def test_importance_table_gives_no_fall_in_auc_for_a_feature_the_scoring_does_not_read():
    rows = importance_rows()

    importance = pipeline.importance_table(score_by_signal, rows[FEATURES], rows["churned"], seed=0)

    assert list(importance.columns) == ["feature", "auc_drop", "auc_drop_std"]
    assert list(importance["feature"]) == ["signal", "ignored", "constant"]
    by_feature = importance.set_index("feature")
    # signal ranks the rows perfectly, so shuffling it can only lower the AUC of 1.
    assert 0 < by_feature.loc["signal", "auc_drop"] <= 1
    assert by_feature.loc["signal", "auc_drop_std"] > 0
    assert by_feature.loc[["ignored", "constant"]].to_numpy().tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_importance_table_reads_the_target_by_the_index_of_the_rows():
    rows = importance_rows().set_axis(range(100, 140))

    importance = pipeline.importance_table(score_by_signal, rows[FEATURES], rows["churned"].iloc[::-1], seed=0)

    expected = pipeline.importance_table(score_by_signal, importance_rows()[FEATURES], importance_rows()["churned"], 0)
    pd.testing.assert_frame_equal(importance, expected)


def test_importance_table_gives_the_same_table_for_the_same_seed_and_another_for_another_seed():
    rows = importance_rows()

    first = pipeline.importance_table(score_by_signal, rows[FEATURES], rows["churned"], seed=0)
    second = pipeline.importance_table(score_by_signal, rows[FEATURES], rows["churned"], seed=0)
    other = pipeline.importance_table(score_by_signal, rows[FEATURES], rows["churned"], seed=1)

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "auc_drop"] != other.loc[0, "auc_drop"]


def test_importance_table_shuffles_a_categorical_feature_and_keeps_its_dtype():
    rows = importance_rows()
    rows["constant"] = rows["constant"].astype("category")
    seen = []

    def score_and_see(shuffled: pd.DataFrame) -> pd.Series:
        seen.append(shuffled["constant"].dtype)
        return score_by_signal(shuffled)

    pipeline.importance_table(score_and_see, rows[FEATURES], rows["churned"], seed=0)

    assert set(seen) == {rows["constant"].dtype}
