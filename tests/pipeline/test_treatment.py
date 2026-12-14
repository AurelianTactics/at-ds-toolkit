"""The categories treatment step learns each categorical feature's levels from the training rows and applies them to any rows."""

import json

import numpy as np
import pandas as pd

from at_ds_toolkit import pipeline

from data.pipeline_treatment import CATEGORIES, OTHER_ROWS, TRAINING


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
