"""Parity tests for missing_summary.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda, polars_eda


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
