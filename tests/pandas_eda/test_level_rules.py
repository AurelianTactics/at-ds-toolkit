"""Tests for the level rules of pandas_eda: a column's levels learned from some rows and applied to others.

The level rules are private helpers, which the modelling and pipeline
packages share, so these tests call them from pandas_eda._helpers. Every
public function that shows a table of levels tests them on the same rows.
"""

import pandas as pd

from at_ds_toolkit.eda.pandas_eda._helpers import _assign_levels, _learn_levels

from data.level_rules import (
    PLAN_OTHER,
    PLAN_OTHER_ORDER,
    PLAN_OTHER_PLACES,
    PLAN_TRAINING,
    SEATS_LEVELS,
    SEATS_OTHER,
    SEATS_OTHER_ORDER,
    SEATS_OTHER_PLACES,
    SEATS_TRAINING,
    TENURE_LEVELS,
    TENURE_OTHER,
    TENURE_OTHER_ORDER,
    TENURE_OTHER_PLACES,
    TENURE_TRAINING,
    TWO_PLANS_OTHER,
    TWO_PLANS_OTHER_ORDER,
    TWO_PLANS_OTHER_PLACES,
    TWO_PLANS_TRAINING,
)


def test_categorical_levels_learned_from_some_rows_place_other_rows():
    levels = _learn_levels(pd.DataFrame(PLAN_TRAINING), "plan", top_n=2, n_buckets=10)
    places, order = _assign_levels(pd.DataFrame(PLAN_OTHER)["plan"], levels)
    assert places.tolist() == PLAN_OTHER_PLACES
    assert order == PLAN_OTHER_ORDER


def test_other_rows_get_other_and_missing_that_the_training_rows_did_not_have():
    levels = _learn_levels(pd.DataFrame(TWO_PLANS_TRAINING), "plan", top_n=2, n_buckets=10)
    places, order = _assign_levels(pd.DataFrame(TWO_PLANS_OTHER)["plan"], levels)
    assert places.tolist() == TWO_PLANS_OTHER_PLACES
    assert order == TWO_PLANS_OTHER_ORDER


def test_numeric_bucket_edges_are_learned_as_plain_floats():
    levels = _learn_levels(pd.DataFrame(TENURE_TRAINING), "tenure", top_n=10, n_buckets=2)
    assert levels == TENURE_LEVELS
    assert [type(edge) for edge in levels["edges"]] == [float, float, float]


def test_buckets_learned_from_some_rows_place_other_rows_below_and_above_them_in_the_end_buckets():
    levels = _learn_levels(pd.DataFrame(TENURE_TRAINING), "tenure", top_n=10, n_buckets=2)
    places, order = _assign_levels(pd.DataFrame(TENURE_OTHER)["tenure"], levels)
    assert places.tolist() == TENURE_OTHER_PLACES
    assert order == TENURE_OTHER_ORDER


def test_numeric_values_are_learned_as_plain_numbers_with_their_text():
    levels = _learn_levels(pd.DataFrame(SEATS_TRAINING), "seats", top_n=10, n_buckets=10)
    assert levels == SEATS_LEVELS
    assert [type(value) for value in levels["values"]] == [float, float, float]


def test_a_numeric_value_never_learned_gets_other():
    levels = _learn_levels(pd.DataFrame(SEATS_TRAINING), "seats", top_n=10, n_buckets=10)
    places, order = _assign_levels(pd.DataFrame(SEATS_OTHER)["seats"], levels)
    assert places.tolist() == SEATS_OTHER_PLACES
    assert order == SEATS_OTHER_ORDER
