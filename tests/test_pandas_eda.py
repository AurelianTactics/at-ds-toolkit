"""Tests for at_ds_toolkit.eda.pandas_eda."""

import re

import pandas as pd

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


# --- categorical_summary ---


def categorical_row(summary, column):
    """Read one column's (n_unique, top, top_pct) from the categorical summary."""
    row = summary.loc[column]
    return row["n_unique"], row["top"], row["top_pct"]


def test_categorical_summary_tie_goes_to_value_that_sorts_first(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "sex") == (2, "female", 50.0)


def test_categorical_summary_includes_boolean_column(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "alone") == (2, True, 60.0)


def test_categorical_summary_top_pct_is_share_of_all_rows_with_some_missing(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "deck") == (3, "B", 40.0)


def test_categorical_summary_column_with_every_value_unique(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "ticket") == (10, "A1", 10.0)


def test_categorical_summary_column_with_single_distinct_value(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "country") == (1, "UK", 100.0)


def test_categorical_summary_includes_category_column(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "klass") == (3, "Third", 50.0)


def test_categorical_summary_all_missing_column_has_no_top(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_has_one_row_per_categorical_column_only(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert list(summary.index) == ["sex", "alone", "deck", "ticket", "country", "cabin", "klass"]
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_categorical_columns_is_empty(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd[["age", "fare", "boarded"]])

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_rows_is_empty(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_displays_the_table_it_returns(passengers_pd, capsys):
    summary = pandas_eda.categorical_summary(passengers_pd)

    out = capsys.readouterr().out
    assert isinstance(summary, pd.DataFrame)
    assert "top_pct" in out
    assert "female" in out
