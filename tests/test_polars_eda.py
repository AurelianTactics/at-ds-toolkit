"""Tests for at_ds_toolkit.eda.polars_eda."""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


def column_line(out, column):
    """Read a column's dtype and non-missing count from the overview block."""
    match = re.search(rf"^{column}\s+(\S+)\s+(\d+)$", out, re.MULTILINE)
    return match.group(1), int(match.group(2))


def test_overview_counts_three_identical_rows_as_two_duplicates(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert "Rows: 10" in out
    assert "Columns: 5" in out
    assert column_line(out, "name") == ("String", 10)
    assert column_line(out, "age") == ("Int64", 9)
    assert column_line(out, "survived") == ("Boolean", 10)
    assert "Memory use:" in out


def test_overview_counts_null_and_nan_as_missing(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert column_line(out, "fare") == ("Float64", 8)


def test_overview_counts_all_missing_column_as_zero_non_missing(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    _, non_missing = column_line(out, "notes")
    assert non_missing == 0


def test_overview_returns_nothing(people_pl):
    assert polars_eda.overview(people_pl) is None


def test_overview_on_empty_dataframe(empty_pl, capsys):
    polars_eda.overview(empty_pl)

    out = capsys.readouterr().out
    assert "Rows: 0" in out
    assert "Columns: 5" in out
    assert column_line(out, "fare") == ("Float64", 0)
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(single_row_pl, capsys):
    polars_eda.overview(single_row_pl)

    out = capsys.readouterr().out
    assert "Rows: 1" in out
    assert column_line(out, "age") == ("Int64", 1)
    assert "Duplicate rows: 0" in out


# --- numeric_summary -------------------------------------------------------


def test_numeric_summary_gives_describe_statistics_zeros_and_unique_counts(
    numbers_pl, numbers_summary
):
    summary = polars_eda.numeric_summary(numbers_pl)

    assert isinstance(summary, pd.DataFrame)
    pd.testing.assert_frame_equal(summary, numbers_summary, check_dtype=False)


def test_numeric_summary_ignores_boolean_datetime_and_string_columns(numbers_pl):
    summary = polars_eda.numeric_summary(numbers_pl)

    assert list(summary.index) == ["visits", "price", "constant", "unrecorded"]


def test_numeric_summary_shows_only_the_requested_percentiles(numbers_pl):
    summary = polars_eda.numeric_summary(numbers_pl, percentiles=[0.01, 0.99])

    assert list(summary.columns) == [
        "count", "mean", "std", "min", "1%", "99%", "max", "n_zeros", "n_unique"
    ]
    # visits sorted 0 0 0 1 2 3 4 5 6 9: 99% at position 8.91 -> 6 + 0.91 * 3.
    assert summary.loc["visits", "1%"] == pytest.approx(0.0)
    assert summary.loc["visits", "99%"] == pytest.approx(8.73)
    # price sorted 0 0 1.5 2.5 2.5 4.5 6.5 8.5: 99% at 6.93 -> 6.5 + 0.93 * 2.
    assert summary.loc["price", "99%"] == pytest.approx(8.36)


def test_numeric_summary_with_no_numeric_columns_is_empty(numbers_pl, numbers_summary):
    summary = polars_eda.numeric_summary(numbers_pl.select("member", "joined", "city"))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_with_no_rows_is_empty(numbers_pl, numbers_summary):
    summary = polars_eda.numeric_summary(numbers_pl.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_on_single_row(numbers_pl):
    summary = polars_eda.numeric_summary(numbers_pl.head(1))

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


def test_numeric_summary_displays_the_table(numbers_pl, capsys):
    polars_eda.numeric_summary(numbers_pl)

    out = capsys.readouterr().out
    assert "n_unique" in out
    assert "visits" in out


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
