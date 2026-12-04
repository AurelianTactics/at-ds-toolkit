"""Parity tests for categorical_summary and numeric_summary.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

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


def test_categorical_summary_parity_on_a_tie_in_a_category_column(shirts_pd, shirts_pl):
    expected = pandas_eda.categorical_summary(shirts_pd)
    actual = polars_eda.categorical_summary(shirts_pl)

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_with_no_rows(empty_pd, empty_pl):
    expected = pandas_eda.categorical_summary(empty_pd)
    actual = polars_eda.categorical_summary(empty_pl)

    pd.testing.assert_frame_equal(actual, expected)


# --- numeric_summary ---------------------------------------------------------


@pytest.mark.parametrize("percentiles", [None, [0.99, 0.01, 0.5], [0.025, 1 / 3]])
def test_numeric_summary_parity(numbers_pd, numbers_pl, percentiles):
    expected = pandas_eda.numeric_summary(numbers_pd, percentiles=percentiles)

    summary = polars_eda.numeric_summary(numbers_pl, percentiles=percentiles)

    pd.testing.assert_frame_equal(summary, expected)


def test_numeric_summary_parity_on_single_row(numbers_pd, numbers_pl):
    expected = pandas_eda.numeric_summary(numbers_pd.head(1))

    summary = polars_eda.numeric_summary(numbers_pl.head(1))

    pd.testing.assert_frame_equal(summary, expected)


def test_numeric_summary_parity_with_no_rows(numbers_pd, numbers_pl):
    expected = pandas_eda.numeric_summary(numbers_pd.head(0))

    summary = polars_eda.numeric_summary(numbers_pl.head(0))

    pd.testing.assert_frame_equal(summary, expected)
