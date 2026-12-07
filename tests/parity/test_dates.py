"""Parity tests for plot_counts_over_time.

The same data fed to both packages gives the same table of counts, and
prints the same lines. The polars version counts all rows, so the demo data
is compared whole.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    "frame, column, options",
    [
        ("signups", "signed_up", {}),  # date column, a missing date, an empty month
        ("signups", "signed_up", {"period": "week"}),
        ("signups", "signed_up", {"segment": "plan", "n_segments": 1}),  # (other) and (missing)
        ("signup_times", "signed_up", {"period": "day"}),  # times of day
        ("no_signups", "signed_up", {"segment": "plan"}),  # no dates at all
        ("churn", "signup_date", {"period": "day"}),  # the demo notebooks' data, all rows
        ("churn", "signup_date", {"period": "week"}),
        ("churn", "signup_date", {}),
        ("churn", "signup_date", {"period": "quarter", "segment": "plan"}),
        ("churn", "signup_date", {"period": "year", "segment": "income", "n_segments": 3}),  # buckets
    ],
)
def test_plot_counts_over_time_parity(frame, column, options, request, capsys):
    expected = pandas_eda.plot_counts_over_time(request.getfixturevalue(f"{frame}_pd"), column, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.plot_counts_over_time(request.getfixturevalue(f"{frame}_pl"), column, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


@pytest.mark.usefixtures("shown_figures")
def test_plot_counts_over_time_parity_on_no_rows(signups_pd, signups_pl):
    expected = pandas_eda.plot_counts_over_time(signups_pd.head(0), "signed_up", segment="plan")

    table = polars_eda.plot_counts_over_time(signups_pl.head(0), "signed_up", segment="plan")

    pd.testing.assert_frame_equal(table, expected)
