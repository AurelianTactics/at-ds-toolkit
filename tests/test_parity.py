"""Parity tests: the same hand-built data fed to both modules gives the same summary.

Each pair of fixtures (``*_pd`` and ``*_pl``) is built from the same data in
conftest.py. Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


# --- missing_summary ---------------------------------------------------------


def test_missing_summary_parity_on_people(people_pd, people_pl):
    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(people_pl),
        pandas_eda.missing_summary(people_pd),
    )


def test_missing_summary_parity_with_mixed_sentinels(sentinels_pd, sentinels_pl):
    na_values = [-999, ""]

    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(sentinels_pl, na_values=na_values),
        pandas_eda.missing_summary(sentinels_pd, na_values=na_values),
    )


def test_missing_summary_parity_with_a_boolean_sentinel(sentinels_pd, sentinels_pl):
    # Sentinels never apply to boolean columns, so only -999 counts here.
    na_values = [True, -999]

    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(sentinels_pl, na_values=na_values),
        pandas_eda.missing_summary(sentinels_pd, na_values=na_values),
    )


def test_missing_summary_parity_on_empty_dataframe(empty_pd, empty_pl):
    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(empty_pl),
        pandas_eda.missing_summary(empty_pd),
    )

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


# --- top_correlations --------------------------------------------------------


@pytest.mark.parametrize("frame", ["ranked", "gaps", "people", "numbers", "passengers", "empty"])
def test_top_correlations_parity(frame, request):
    expected = pandas_eda.top_correlations(request.getfixturevalue(f"{frame}_pd"))

    summary = polars_eda.top_correlations(request.getfixturevalue(f"{frame}_pl"))

    pd.testing.assert_frame_equal(summary, expected)


# --- plot_numeric_by_target --------------------------------------------------


@pytest.mark.parametrize(
    "frame, target",
    [
        ("by_target", "survived"),  # integer 0/1 target
        ("by_target", "klass"),  # string target with missing values
        ("people", "survived"),  # boolean target, features with null and NaN
        ("empty", "survived"),  # no rows
    ],
)
def test_plot_numeric_by_target_parity(frame, target, request):
    expected = pandas_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pd"), target)

    table = polars_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pl"), target)

    pd.testing.assert_frame_equal(table, expected)
