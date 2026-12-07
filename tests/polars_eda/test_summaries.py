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


# --- level_counts ------------------------------------------------------------


def levels_of(table, column):
    """Read one column's (level, n, pct) rows from a level_counts table, in order."""
    rows = table[table["column"] == column]
    return list(zip(rows["level"], rows["n"], rows["pct"]))


def test_level_counts_keeps_top_n_levels_then_other(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "visits") == [("3", 4, 40.0), ("1", 3, 30.0), ("(other)", 3, 30.0)]


def test_level_counts_shows_missing_last_even_when_rarer_than_the_top_levels(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "colour")[-1] == ("(missing)", 1, 10.0)


def test_level_counts_tie_goes_to_value_that_sorts_first(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "colour") == [
        ("red", 4, 40.0), ("blue", 2, 20.0), ("(other)", 3, 30.0), ("(missing)", 1, 10.0)
    ]


def test_level_counts_shows_negative_zero_as_zero(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "score") == [
        ("0.0", 3, 30.0), ("1.5", 3, 30.0), ("(other)", 2, 20.0), ("(missing)", 2, 20.0)
    ]


def test_level_counts_shows_boolean_and_datetime_levels_as_text(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "member") == [("True", 7, 70.0), ("False", 3, 30.0)]
    assert levels_of(table, "joined") == [
        ("2024-01-01 00:00:00", 6, 60.0), ("2024-02-01 09:30:00", 3, 30.0), ("(missing)", 1, 10.0)
    ]


def test_level_counts_all_missing_column_has_one_missing_level(levels_pl):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    assert levels_of(table, "notes") == [("(missing)", 10, 100.0)]


def test_level_counts_gives_every_column_in_order_with_pcts_adding_up_to_100(
    levels_pl, levels_top_2
):
    table = polars_eda.level_counts(levels_pl, top_n=2)

    pd.testing.assert_frame_equal(table, levels_top_2)
    assert table.groupby("column")["pct"].sum().tolist() == [100.0] * 6


def test_level_counts_shows_only_the_named_columns_in_the_order_given(levels_pl):
    table = polars_eda.level_counts(levels_pl, columns=["member", "visits"], top_n=2)

    assert table["column"].unique().tolist() == ["member", "visits"]


def test_level_counts_unknown_column_raises_naming_it(levels_pl):
    with pytest.raises(ValueError, match="'colur'"):
        polars_eda.level_counts(levels_pl, columns=["colour", "colur"])


def test_level_counts_returns_a_pandas_dataframe(levels_pl):
    table = polars_eda.level_counts(levels_pl)

    assert isinstance(table, pd.DataFrame)


def test_level_counts_with_no_rows_is_empty(levels_pl, level_table):
    table = polars_eda.level_counts(levels_pl.head(0))

    pd.testing.assert_frame_equal(table, level_table([]))


def test_level_counts_on_single_row(levels_pl, level_table):
    table = polars_eda.level_counts(levels_pl.head(1))

    expected = level_table(
        [
            ("colour", "red", 1, 100.0),
            ("score", "1.5", 1, 100.0),
            ("visits", "3", 1, 100.0),
            ("member", "True", 1, 100.0),
            ("joined", "2024-01-01 00:00:00", 1, 100.0),
            ("notes", "(missing)", 1, 100.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_level_counts_displays_the_table_rounded_to_3_decimals_with_no_index_column(
    levels_pl, first_three_levels_display, every_column_printed, capsys
):
    table = polars_eda.level_counts(levels_pl.head(3))

    out = capsys.readouterr().out
    assert out.strip() == first_three_levels_display.to_string().strip()
    assert "e+" not in out and "e-" not in out
    assert table.loc[0, "pct"] == 2 / 3 * 100  # returned at full precision


# --- similar_levels ----------------------------------------------------------


def similar_of(table, column):
    """Read one column's (shared_form, level, n) rows from a similar_levels table, in order."""
    rows = table[table["column"] == column]
    return list(zip(rows["shared_form"], rows["level"], rows["n"]))


def test_similar_levels_lists_levels_that_differ_by_case_spacing_or_punctuation_together(
    similar_pl, similar_found
):
    table = polars_eda.similar_levels(similar_pl)

    assert isinstance(table, pd.DataFrame)
    pd.testing.assert_frame_equal(table, similar_found)


def test_similar_levels_leaves_out_levels_that_match_no_other_level(similar_pl):
    table = polars_eda.similar_levels(similar_pl)

    assert not {"E-mail", "email", "Podcast", "Plus"} & set(table["level"])


def test_similar_levels_orders_groups_by_total_rows_then_levels_by_n_with_ties_by_text(similar_pl):
    table = polars_eda.similar_levels(similar_pl)

    assert similar_of(table, "source") == [
        ("web search", "Web Search", 3),
        ("web search", "web-search", 2),
        ("web search", "WEB_SEARCH ", 1),
        ("friend", " Friend", 1),
        ("friend", "friend", 1),
        ("social media", "Social  Media", 1),
        ("social media", "social media", 1),
    ]


def test_similar_levels_works_on_enum_and_boolean_columns_and_ignores_missing_values(similar_pl):
    table = polars_eda.similar_levels(similar_pl, columns=["plan", "member", "notes"])

    assert table["column"].unique().tolist() == ["plan"]
    assert similar_of(table, "plan") == [
        ("basic", "Basic", 6), ("basic", "basic", 1), ("pro", "Pro", 4), ("pro", "pro.", 1)
    ]


def test_similar_levels_works_on_a_categorical_column(similar_pl):
    df = similar_pl.with_columns(pl.col("source").cast(pl.Categorical))

    table = polars_eda.similar_levels(df, columns=["source"])

    assert similar_of(table, "source")[:3] == [
        ("web search", "Web Search", 3), ("web search", "web-search", 2), ("web search", "WEB_SEARCH ", 1)
    ]


def test_similar_levels_checks_only_the_named_columns(similar_pl):
    table = polars_eda.similar_levels(similar_pl, columns=["source"])

    assert table["column"].unique().tolist() == ["source"]
    assert len(table) == 7


@pytest.mark.parametrize(
    ("column", "message"),
    [("sourc", "'sourc' is not in the DataFrame"), ("visits", "'visits' is not a categorical column")],
)
def test_similar_levels_unknown_or_not_categorical_column_raises_naming_it(similar_pl, column, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.similar_levels(similar_pl, columns=["source", column])


def test_similar_levels_with_nothing_found_prints_so_and_returns_an_empty_table(
    similar_pl, similar_table, capsys
):
    table = polars_eda.similar_levels(similar_pl, columns=["member", "notes"])

    assert capsys.readouterr().out == "No column has similar levels.\n"
    pd.testing.assert_frame_equal(table, similar_table([]))


def test_similar_levels_with_no_rows_finds_nothing(similar_pl, similar_table):
    table = polars_eda.similar_levels(similar_pl.head(0))

    pd.testing.assert_frame_equal(table, similar_table([]))


def test_similar_levels_does_not_change_the_data(similar_pl):
    before = similar_pl.clone()

    polars_eda.similar_levels(similar_pl)

    assert similar_pl.equals(before)


def test_similar_levels_displays_the_table_with_no_index_column_added(
    similar_pl, similar_found, every_column_printed, capsys
):
    polars_eda.similar_levels(similar_pl)

    assert capsys.readouterr().out.strip() == similar_found.to_string().strip()
