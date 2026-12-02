"""Tests for at_ds_toolkit.eda.pandas_eda."""

import re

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
