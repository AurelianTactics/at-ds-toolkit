"""Parity tests: pandas_eda and polars_eda give the same summary for the same data."""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda, polars_eda


# --- categorical_summary ---


def test_categorical_summary_parity_on_passengers(passengers_pd, passengers_pl):
    expected = pandas_eda.categorical_summary(passengers_pd)
    actual = polars_eda.categorical_summary(passengers_pl)

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_on_people(people_pd, people_pl):
    expected = pandas_eda.categorical_summary(people_pd)
    actual = polars_eda.categorical_summary(people_pl)

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_with_no_rows(empty_pd, empty_pl):
    expected = pandas_eda.categorical_summary(empty_pd)
    actual = polars_eda.categorical_summary(empty_pl)

    pd.testing.assert_frame_equal(actual, expected)
