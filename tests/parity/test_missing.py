"""Parity tests for missing_summary.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.missing import SENTINELS, TOGETHER
from data.overview import PEOPLE, empty


def test_missing_summary_parity_on_people():
    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(frame(PEOPLE, "polars")),
        pandas_eda.missing_summary(frame(PEOPLE, "pandas")),
    )


def test_missing_summary_parity_with_mixed_sentinels():
    na_values = [-999, ""]

    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(frame(SENTINELS, "polars"), na_values=na_values),
        pandas_eda.missing_summary(frame(SENTINELS, "pandas"), na_values=na_values),
    )


def test_missing_summary_parity_with_a_boolean_sentinel():
    # Sentinels never apply to boolean columns, so only -999 counts here.
    na_values = [True, -999]

    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(frame(SENTINELS, "polars"), na_values=na_values),
        pandas_eda.missing_summary(frame(SENTINELS, "pandas"), na_values=na_values),
    )


def test_missing_summary_parity_on_empty_dataframe():
    pd.testing.assert_frame_equal(
        polars_eda.missing_summary(frame(empty, "polars")),
        pandas_eda.missing_summary(frame(empty, "pandas")),
    )


def test_top_missing_together_parity_with_sentinels():
    pd.testing.assert_frame_equal(
        polars_eda.top_missing_together(frame(TOGETHER, "polars"), na_values=[-999]),
        pandas_eda.top_missing_together(frame(TOGETHER, "pandas"), na_values=[-999]),
    )


def test_top_missing_together_parity_with_mixed_sentinels():
    pd.testing.assert_frame_equal(
        polars_eda.top_missing_together(frame(SENTINELS, "polars"), na_values=[-999, ""]),
        pandas_eda.top_missing_together(frame(SENTINELS, "pandas"), na_values=[-999, ""]),
    )


def test_top_missing_together_parity_on_empty_dataframe():
    pd.testing.assert_frame_equal(
        polars_eda.top_missing_together(frame(empty, "polars")),
        pandas_eda.top_missing_together(frame(empty, "pandas")),
    )


def test_top_missing_together_parity_on_the_demo_data(churn_pd, churn_pl):
    # plan's "" sentinels are text in both reads, so they count only through na_values.
    na_values = [-999, "", "none"]

    pd.testing.assert_frame_equal(
        polars_eda.top_missing_together(churn_pl, n=1000, na_values=na_values),
        pandas_eda.top_missing_together(churn_pd, n=1000, na_values=na_values),
    )
