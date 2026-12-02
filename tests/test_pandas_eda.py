"""Tests for at_ds_toolkit.eda.pandas_eda."""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda


def non_missing_count(out, column):
    """Read a column's non-missing count from pandas' info() output."""
    match = re.search(rf"\b{column}\s+(\d+) non-null", out)
    return int(match.group(1))


def test_overview_counts_three_identical_rows_as_two_duplicates(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "10 entries" in out
    assert "total 5 columns" in out
    assert re.search(r"\bfare\s+8 non-null\s+float64", out)
    assert non_missing_count(out, "name") == 10
    assert non_missing_count(out, "age") == 9
    assert non_missing_count(out, "survived") == 10
    assert "memory usage" in out


def test_overview_counts_all_missing_column_as_zero_non_missing(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert non_missing_count(out, "notes") == 0


def test_overview_returns_nothing(people_pd):
    assert pandas_eda.overview(people_pd) is None


def test_overview_on_empty_dataframe(empty_pd, capsys):
    pandas_eda.overview(empty_pd)

    out = capsys.readouterr().out
    assert "0 entries" in out
    assert "total 5 columns" in out
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(single_row_pd, capsys):
    pandas_eda.overview(single_row_pd)

    out = capsys.readouterr().out
    assert "1 entries" in out
    assert non_missing_count(out, "age") == 1
    assert "Duplicate rows: 0" in out


# --- numeric_summary -------------------------------------------------------


def test_numeric_summary_gives_describe_statistics_zeros_and_unique_counts(
    numbers_pd, numbers_summary
):
    summary = pandas_eda.numeric_summary(numbers_pd)

    pd.testing.assert_frame_equal(summary, numbers_summary, check_dtype=False)


def test_numeric_summary_ignores_boolean_datetime_and_string_columns(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd)

    assert list(summary.index) == ["visits", "price", "constant", "unrecorded"]


def test_numeric_summary_shows_only_the_requested_percentiles(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd, percentiles=[0.01, 0.99])

    assert list(summary.columns) == [
        "count", "mean", "std", "min", "1%", "99%", "max", "n_zeros", "n_unique"
    ]
    # visits sorted 0 0 0 1 2 3 4 5 6 9: 99% at position 8.91 -> 6 + 0.91 * 3.
    assert summary.loc["visits", "1%"] == pytest.approx(0.0)
    assert summary.loc["visits", "99%"] == pytest.approx(8.73)
    # price sorted 0 0 1.5 2.5 2.5 4.5 6.5 8.5: 99% at 6.93 -> 6.5 + 0.93 * 2.
    assert summary.loc["price", "99%"] == pytest.approx(8.36)


def test_numeric_summary_with_no_numeric_columns_is_empty(numbers_pd, numbers_summary):
    summary = pandas_eda.numeric_summary(numbers_pd[["member", "joined", "city"]])

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_with_no_rows_is_empty(numbers_pd, numbers_summary):
    summary = pandas_eda.numeric_summary(numbers_pd.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_on_single_row(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd.head(1))

    nan = float("nan")
    expected = pd.DataFrame.from_dict(
        {
            "visits": [1, 0, nan, 0, 0, 0, 0, 0, 1, 1],
            "price": [1, 1.5, nan, 1.5, 1.5, 1.5, 1.5, 1.5, 0, 1],
            "constant": [1, 7, nan, 7, 7, 7, 7, 7, 0, 1],
            "unrecorded": [0, nan, nan, nan, nan, nan, nan, nan, 0, 0],
        },
        orient="index",
        columns=["count", "mean", "std", "min", "25%", "50%", "75%", "max", "n_zeros", "n_unique"],
    )
    pd.testing.assert_frame_equal(summary, expected, check_dtype=False)


def test_numeric_summary_displays_the_table(numbers_pd, capsys):
    pandas_eda.numeric_summary(numbers_pd)

    out = capsys.readouterr().out
    assert "n_unique" in out
    assert "visits" in out
