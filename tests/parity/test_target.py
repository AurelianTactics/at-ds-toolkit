"""Parity tests for plot_numeric_by_target and target_rate_table.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance; the target rate tables'
levels, bucket labels included, are text and must match exactly.
"""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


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


# --- target_rate_table -------------------------------------------------------


@pytest.mark.parametrize(
    "frame, target, options",
    [
        ("rates", "survived", {"top_n": 2, "n_buckets": 3}),  # every kind of level
        ("rates", "survived", {}),  # default top_n and n_buckets
        ("rates", "survived", {"columns": ["fare", "alone"], "n_buckets": 2}),
        ("games", "won", {}),  # True/False target
        ("people", "survived", {}),  # boolean target, features with null and NaN
        ("empty", "survived", {}),  # no rows
        ("awkward", "y", {}),  # ties, skew, floats, edges on values, 10 buckets
        ("awkward", "y", {"n_buckets": 3}),
        ("awkward", "y", {"n_buckets": 7}),
        ("titanic", "survived", {}),  # the demo notebooks' data
        ("titanic", "survived", {"top_n": 3, "n_buckets": 4}),
    ],
)
def test_target_rate_table_parity(frame, target, options, request):
    expected = pandas_eda.target_rate_table(request.getfixturevalue(f"{frame}_pd"), target, **options)

    table = polars_eda.target_rate_table(request.getfixturevalue(f"{frame}_pl"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_on_a_single_row(rates_pd, rates_pl):
    expected = pandas_eda.target_rate_table(rates_pd.head(1), "survived")

    table = polars_eda.target_rate_table(rates_pl.head(1), "survived")

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_with_integers_missing_only_where_the_target_is():
    # pandas stores k as floats because of row 2, whose target is missing,
    # so its levels are "1.0" and "2.0"; polars shows the same.
    data = {"t": [0, 1, None], "k": [1, 2, None]}

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "t")

    table = polars_eda.target_rate_table(pl.DataFrame(data), "t")

    assert list(table.index.get_level_values("level")) == ["(all rows)", "1.0", "2.0"]
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("seed", range(40))
def test_target_rate_table_parity_on_random_numbers(seed, random_numbers):
    # 301 random rows; the number of buckets changes with the seed (1 to 14).
    # Many quantiles fall exactly on a value, where an edge that is off by
    # the last bit would move rows to the next bucket.
    data = random_numbers(seed)
    n_buckets = seed % 14 + 1

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "y", n_buckets=n_buckets)

    table = polars_eda.target_rate_table(pl.DataFrame(data), "y", n_buckets=n_buckets)

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_with_a_true_false_target_that_has_missing_values():
    # pandas stores True/False with a missing value as objects.
    data = {"won": [True, None, False, True], "hand": ["L", "R", "R", None]}

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "won")

    table = polars_eda.target_rate_table(pl.DataFrame(data), "won")

    pd.testing.assert_frame_equal(table, expected)
