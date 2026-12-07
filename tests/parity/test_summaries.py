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


# --- level_counts ------------------------------------------------------------


@pytest.mark.parametrize(
    ("frame", "options"),
    [
        ("levels", {}),
        ("levels", {"top_n": 2}),
        ("passengers", {"top_n": 3}),  # a category column and an all-missing column
        ("numbers", {}),  # null and NaN, an all-missing float column
        ("churn", {}),  # the demo notebooks' data: dates, "" sentinels, integers with missing values
        ("churn", {"top_n": 3, "columns": ["plan", "income", "dob", "autopay"]}),
    ],
)
def test_level_counts_parity(frame, options, request):
    expected = pandas_eda.level_counts(request.getfixturevalue(f"{frame}_pd"), **options)

    table = polars_eda.level_counts(request.getfixturevalue(f"{frame}_pl"), **options)

    pd.testing.assert_frame_equal(table, expected)


def test_level_counts_parity_on_a_single_row(levels_pd, levels_pl):
    expected = pandas_eda.level_counts(levels_pd.head(1))

    table = polars_eda.level_counts(levels_pl.head(1))

    pd.testing.assert_frame_equal(table, expected)


def test_level_counts_parity_with_no_rows(levels_pd, levels_pl):
    expected = pandas_eda.level_counts(levels_pd.head(0))

    table = polars_eda.level_counts(levels_pl.head(0))

    pd.testing.assert_frame_equal(table, expected)


# --- similar_levels ----------------------------------------------------------


@pytest.mark.parametrize(
    ("frame", "options"),
    [
        ("similar", {}),  # a category column, a boolean column, an all-missing column
        ("similar", {"columns": ["member", "notes"]}),  # nothing found
        ("passengers", {}),
        ("churn", {}),  # the demo notebooks' data: referral_source's levels are written several ways
        ("churn", {"columns": ["referral_source"]}),
    ],
)
def test_similar_levels_parity(frame, options, request):
    expected = pandas_eda.similar_levels(request.getfixturevalue(f"{frame}_pd"), **options)

    table = polars_eda.similar_levels(request.getfixturevalue(f"{frame}_pl"), **options)

    pd.testing.assert_frame_equal(table, expected)


def test_similar_levels_parity_with_no_rows(similar_pd, similar_pl):
    expected = pandas_eda.similar_levels(similar_pd.head(0))

    table = polars_eda.similar_levels(similar_pl.head(0))

    pd.testing.assert_frame_equal(table, expected)
