"""The categories treatment step learns each categorical feature's levels from the training rows and applies them to any rows."""

import json

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_treatment import (
    CATEGORIES,
    IMPUTE,
    IMPUTED_INCOME,
    NUMERIC_OTHER_ROWS,
    NUMERIC_TRAINING,
    ONE_HOT_OTHER_ROWS,
    ONE_HOT_TOP_2,
    OTHER_ROWS,
    SCALE,
    SCALED_INCOME,
    SCALED_TENURE_MONTHS,
    TRAINING,
)


def test_learn_categories_learns_each_categorical_features_levels_most_frequent_first():
    assert pipeline.learn_categories(pd.DataFrame(TRAINING)) == CATEGORIES


def test_learn_categories_returns_values_that_survive_json():
    learned = pipeline.learn_categories(pd.DataFrame(TRAINING))

    assert json.loads(json.dumps(learned)) == CATEGORIES


def test_apply_categories_makes_each_learned_feature_a_category_of_the_learned_levels():
    treated = pipeline.apply_categories(pd.DataFrame(TRAINING), CATEGORIES)

    for name, levels in CATEGORIES.items():
        assert treated[name].cat.categories.tolist() == levels
    assert treated["contract_type"].tolist()[:6] == TRAINING["contract_type"][:6]
    assert pd.isna(treated["contract_type"].iloc[6])


def test_apply_categories_makes_a_level_the_training_rows_never_had_missing():
    treated = pipeline.apply_categories(pd.DataFrame(OTHER_ROWS), CATEGORIES)

    assert treated["contract_type"].tolist() == ["yearly", np.nan, np.nan]
    assert treated["plan"].tolist() == [np.nan, "a", "c"]
    assert treated["plan"].cat.categories.tolist() == ["c", "a", "b"]


def test_apply_categories_leaves_the_numeric_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(OTHER_ROWS)

    treated = pipeline.apply_categories(rows, CATEGORIES)

    assert treated["tenure_months"].tolist() == [9, 10, 11]
    pd.testing.assert_frame_equal(rows, pd.DataFrame(OTHER_ROWS))


# --- impute ------------------------------------------------------------------


def test_learn_impute_learns_each_numeric_features_median_in_the_training_rows():
    assert pipeline.learn_impute(pd.DataFrame(NUMERIC_TRAINING)) == IMPUTE


def test_learn_impute_returns_values_that_survive_json():
    learned = pipeline.learn_impute(pd.DataFrame(NUMERIC_TRAINING))

    assert json.loads(json.dumps(learned)) == IMPUTE


def test_apply_impute_fills_each_missing_value_with_the_learned_median():
    treated = pipeline.apply_impute(pd.DataFrame(NUMERIC_OTHER_ROWS), IMPUTE)

    assert treated["income"].tolist() == IMPUTED_INCOME
    assert treated["tenure_months"].tolist() == [5, 2, 0]


def test_apply_impute_leaves_the_other_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(NUMERIC_OTHER_ROWS)

    treated = pipeline.apply_impute(rows, IMPUTE)

    pd.testing.assert_frame_equal(treated[["plan", "autopay"]], rows[["plan", "autopay"]])
    pd.testing.assert_frame_equal(rows, pd.DataFrame(NUMERIC_OTHER_ROWS))


# --- scale -------------------------------------------------------------------


def test_learn_scale_learns_each_numeric_features_mean_and_standard_deviation_in_the_training_rows():
    assert pipeline.learn_scale(pd.DataFrame(NUMERIC_TRAINING)) == SCALE


def test_learn_scale_returns_values_that_survive_json():
    learned = pipeline.learn_scale(pd.DataFrame(NUMERIC_TRAINING))

    assert json.loads(json.dumps(learned)) == SCALE


def test_learn_scale_says_a_feature_with_one_value_in_the_training_rows_cannot_be_scaled():
    training = pd.DataFrame(NUMERIC_TRAINING).assign(tenure_months=4)

    message = r"^Feature 'tenure_months' has one value in the training rows, or none, so the scale step cannot"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_scale(training)


def test_apply_scale_standardises_each_learned_feature_with_its_learned_mean_and_standard_deviation():
    treated = pipeline.apply_scale(pd.DataFrame(NUMERIC_OTHER_ROWS), SCALE)

    assert treated["income"].tolist()[1:] == SCALED_INCOME[1:]
    assert pd.isna(treated["income"].iloc[0])
    assert treated["tenure_months"].tolist() == SCALED_TENURE_MONTHS


def test_apply_scale_leaves_the_other_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(NUMERIC_OTHER_ROWS)

    treated = pipeline.apply_scale(rows, SCALE)

    pd.testing.assert_frame_equal(treated[["plan", "autopay"]], rows[["plan", "autopay"]])
    pd.testing.assert_frame_equal(rows, pd.DataFrame(NUMERIC_OTHER_ROWS))


# --- one_hot -----------------------------------------------------------------


def test_learn_one_hot_learns_each_categorical_features_top_levels_in_the_training_rows():
    assert pipeline.learn_one_hot(pd.DataFrame(TRAINING), top_n=2) == ONE_HOT_TOP_2


def test_learn_one_hot_learns_the_top_10_levels_by_default():
    assert pipeline.learn_one_hot(pd.DataFrame(TRAINING)) == CATEGORIES


def test_learn_one_hot_returns_values_that_survive_json():
    learned = pipeline.learn_one_hot(pd.DataFrame(TRAINING), top_n=2)

    assert json.loads(json.dumps(learned)) == ONE_HOT_TOP_2


def test_apply_one_hot_turns_each_learned_feature_into_0_1_columns_for_its_top_levels_other_and_missing():
    treated = pipeline.apply_one_hot(pd.DataFrame(OTHER_ROWS), ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(treated, pd.DataFrame(ONE_HOT_OTHER_ROWS))


def test_apply_one_hot_gives_the_same_columns_to_rows_that_hold_only_some_levels():
    rows = pd.DataFrame(OTHER_ROWS).iloc[[0]]

    treated = pipeline.apply_one_hot(rows, ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(treated, pd.DataFrame(ONE_HOT_OTHER_ROWS).iloc[[0]])


def test_apply_one_hot_leaves_the_rows_given_as_they_were():
    rows = pd.DataFrame(OTHER_ROWS)

    pipeline.apply_one_hot(rows, ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(rows, pd.DataFrame(OTHER_ROWS))


def test_learn_one_hot_says_two_top_levels_of_a_feature_have_the_same_text():
    training = pd.DataFrame({"plan": [1, "1", 1, "1", "2"]})

    with pytest.raises(ValueError, match=r"^Feature 'plan' has two top levels whose text is '1', so the one_hot step"):
        pipeline.learn_one_hot(training)
