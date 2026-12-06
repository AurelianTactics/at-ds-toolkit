"""Tests for categorical_summary and numeric_summary in polars_eda."""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda


# --- categorical_summary ---


def categorical_row(summary, column):
    """Read one column's (n_unique, top, top_pct) from the categorical summary."""
    row = summary.loc[column]
    return row["n_unique"], row["top"], row["top_pct"]


def test_categorical_summary_tie_goes_to_value_that_sorts_first(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert categorical_row(summary, "sex") == (2, "female", 50.0)


def test_categorical_summary_tie_ignores_the_declared_category_order(shirts_pl):
    summary = polars_eda.categorical_summary(shirts_pl)

    assert categorical_row(summary, "size") == (3, "large", 37.5)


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


def test_categorical_summary_returns_a_pandas_table(passengers_pl):
    summary = polars_eda.categorical_summary(passengers_pl)

    assert isinstance(summary, pd.DataFrame)


def test_categorical_summary_displays_column_names_as_a_column_rounded_to_3_decimals(
    passengers_pl, first_three_passengers_display, every_column_printed, capsys
):
    polars_eda.categorical_summary(passengers_pl.head(3))

    out = capsys.readouterr().out
    assert out.strip() == first_three_passengers_display.to_string().strip()
    assert "e+" not in out and "e-" not in out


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


def test_numeric_summary_displays_column_names_as_a_column_with_whole_counts_and_3_decimals(
    numbers_pl, numbers_display, every_column_printed, capsys
):
    polars_eda.numeric_summary(numbers_pl)

    out = capsys.readouterr().out
    assert out.strip() == numbers_display.to_string().strip()
    assert "e+" not in out and "e-" not in out
