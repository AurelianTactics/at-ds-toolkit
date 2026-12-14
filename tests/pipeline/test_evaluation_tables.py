"""The lift and calibration tables by decile of the prediction, and the importance table, for every algorithm."""

import pandas as pd

from at_ds_toolkit import pipeline

from data.pipeline_evaluation_tables import (
    FLAT_CALIBRATED,
    SCORED_DECILES,
    expected_calibration_table,
    expected_flat_calibration_table,
    expected_lift_table,
    importance_rows,
    score_by_signal,
)

# The features of importance_rows(), in their order.
FEATURES = ["ignored", "signal", "constant"]

# --- lift_table ----------------------------------------------------------------


def test_lift_table_gives_each_deciles_rows_target_rate_and_lift_worked_out_by_hand():
    scored = pd.DataFrame(SCORED_DECILES)

    lift = pipeline.lift_table(scored["row_set"], scored["target"], scored["prediction"])

    pd.testing.assert_frame_equal(lift, expected_lift_table())


def test_lift_table_reads_the_rows_by_their_index_and_places_tied_rows_in_their_order():
    scored = pd.DataFrame(SCORED_DECILES, index=range(100, 135))
    target = scored["target"].iloc[::-1]

    lift = pipeline.lift_table(scored["row_set"], target, scored["prediction"])

    pd.testing.assert_frame_equal(lift, expected_lift_table())


# --- calibration_table -----------------------------------------------------------


def test_calibration_table_gives_each_deciles_mean_prediction_and_target_rate_worked_out_by_hand():
    scored = pd.DataFrame(SCORED_DECILES)

    calibration = pipeline.calibration_table(scored["row_set"], scored["target"], scored["prediction"])

    pd.testing.assert_frame_equal(calibration, expected_calibration_table())


def test_calibration_table_adds_the_calibrated_predictions_of_the_same_deciles_after_those_before():
    scored = pd.DataFrame(SCORED_DECILES, index=range(100, 135))
    calibrated = pd.Series(FLAT_CALIBRATED, index=scored.index[::-1])

    calibration = pipeline.calibration_table(scored["row_set"], scored["target"], scored["prediction"], calibrated)

    pd.testing.assert_frame_equal(calibration, expected_flat_calibration_table())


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
