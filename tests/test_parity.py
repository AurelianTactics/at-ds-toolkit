"""Parity tests: the same hand-built data fed to both modules gives the same summary.

Each pair of fixtures (``*_pd`` and ``*_pl``) is built from the same data in
conftest.py. Floats are compared with pandas' default tolerance.
"""

import pandas as pd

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


def test_categorical_summary_parity_with_no_rows(empty_pd, empty_pl):
    expected = pandas_eda.categorical_summary(empty_pd)
    actual = polars_eda.categorical_summary(empty_pl)

    pd.testing.assert_frame_equal(actual, expected)
