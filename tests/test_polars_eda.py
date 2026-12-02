"""Tests for at_ds_toolkit.eda.polars_eda."""

import re

import pandas as pd
import polars as pl

from at_ds_toolkit.eda import polars_eda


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


# --- categorical_summary ---


def categorical_row(summary, column):
    """Read one column's (n_unique, top, top_pct) from the categorical summary."""
    row = summary.loc[column]
    return row["n_unique"], row["top"], row["top_pct"]


def test_categorical_summary_tie_goes_to_value_that_sorts_first(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "sex") == (2, "female", 50.0)


def test_categorical_summary_includes_boolean_column(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "alone") == (2, True, 60.0)


def test_categorical_summary_top_pct_is_share_of_all_rows_with_some_missing(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "deck") == (3, "B", 40.0)


def test_categorical_summary_column_with_every_value_unique(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "ticket") == (10, "A1", 10.0)


def test_categorical_summary_column_with_single_distinct_value(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "country") == (1, "UK", 100.0)


def test_categorical_summary_includes_category_column(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "klass") == (3, "Third", 50.0)


def test_categorical_summary_all_missing_column_has_no_top(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_all_missing_string_column_has_no_top(passengers_pl):
    df = passengers_pl.with_columns(pl.col("cabin").cast(pl.String))

    summary = polars_eda.categorical_summary(df)

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_has_one_row_per_categorical_column_only(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert list(summary.index) == ["sex", "alone", "deck", "ticket", "country", "cabin", "klass"]
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_categorical_columns_is_empty(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl.select("age", "fare", "boarded"))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_rows_is_empty(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_displays_and_returns_a_pandas_table(passengers_pl, capsys):
    summary = polars_eda.categorical_summary(passengers_pl)

    out = capsys.readouterr().out
    assert isinstance(summary, pd.DataFrame)
    assert "top_pct" in out
    assert "female" in out
