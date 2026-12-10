"""Tests for categorical_summary and numeric_summary in polars_eda."""

import re

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda

from data.summaries import (
    CROSS,
    LEVELS,
    NUMBERS,
    PASSENGERS_RARE_AT_25,
    RARE,
    SIMILAR_TIES,
    TAILS,
    TAILS_OUTLIERS,
    TAILS_SKEW,
    WIDE_CROSS,
    age_by_colour_counts,
    colour_by_size_all_pct,
    colour_by_size_column_pct,
    colour_by_size_column_pct_display,
    colour_by_size_counts,
    colour_by_size_row_pct,
    cross,
    first_three_levels_display,
    first_three_passengers_display,
    level_table,
    levels_top_2,
    numbers_display,
    numbers_summary,
    passengers,
    shirts,
    similar,
    similar_found,
    similar_table,
    similar_ties_found,
    wide_cross_display,
)
from data.target import EMPTY_BUCKET

# --- categorical_summary ---


def categorical_row(summary, column):
    """Read one column's (n_unique, top, top_pct) from the categorical summary."""
    row = summary.loc[column]
    return row["n_unique"], row["top"], row["top_pct"]


def test_categorical_summary_tie_goes_to_value_that_sorts_first():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "sex") == (2, "female", 50.0)


def test_categorical_summary_tie_ignores_the_declared_category_order():
    summary = polars_eda.categorical_summary(shirts("polars"))

    assert categorical_row(summary, "size") == (3, "large", 37.5)


def test_categorical_summary_includes_boolean_column():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "alone") == (2, True, 60.0)


def test_categorical_summary_top_pct_is_share_of_all_rows_with_some_missing():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "deck") == (3, "B", 40.0)


def test_categorical_summary_column_with_every_value_unique():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "ticket") == (10, "A1", 10.0)


def test_categorical_summary_column_with_single_distinct_value():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "country") == (1, "UK", 100.0)


def test_categorical_summary_includes_category_column():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert categorical_row(summary, "klass") == (3, "Third", 50.0)


def test_categorical_summary_all_missing_column_has_no_top():
    summary = polars_eda.categorical_summary(passengers("polars"))

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_all_missing_string_column_has_no_top():
    df = passengers("polars").with_columns(pl.col("cabin").cast(pl.String))

    summary = polars_eda.categorical_summary(df)

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_has_one_row_per_categorical_column_only():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert list(summary.index) == ["sex", "alone", "deck", "ticket", "country", "cabin", "klass"]
    assert list(summary.columns) == ["n_unique", "top", "top_pct", "n_rare"]


def test_categorical_summary_with_no_categorical_columns_is_empty():
    summary = polars_eda.categorical_summary(passengers("polars").select("age", "fare", "boarded"))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct", "n_rare"]


def test_categorical_summary_with_no_rows_is_empty():
    summary = polars_eda.categorical_summary(passengers("polars").head(0))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct", "n_rare"]


def test_categorical_summary_returns_a_pandas_table():
    summary = polars_eda.categorical_summary(passengers("polars"))

    assert isinstance(summary, pd.DataFrame)


def test_categorical_summary_counts_levels_held_by_less_than_rare_pct_of_rows():
    summary = polars_eda.categorical_summary(pl.DataFrame(RARE))

    assert summary.loc["source", "n_rare"] == 2
    assert summary.loc["plan", "n_rare"] == 0


def test_categorical_summary_n_rare_with_a_chosen_rare_pct():
    summary = polars_eda.categorical_summary(passengers("polars"), rare_pct=25)

    assert summary["n_rare"].to_dict() == PASSENGERS_RARE_AT_25


def test_categorical_summary_n_rare_leaves_out_unused_categories():
    # plan: Basic 6, Pro 4, then basic, pro. and Plus 1 each, of 14 rows;
    # the category BASIC is never used. Under 10% means 1 row: 3 levels.
    summary = polars_eda.categorical_summary(similar("polars"), rare_pct=10)

    assert summary.loc["plan", "n_rare"] == 3


def test_categorical_summary_displays_column_names_as_a_column_rounded_to_3_decimals(every_column_printed, capsys):
    polars_eda.categorical_summary(passengers("polars").head(3))

    out = capsys.readouterr().out
    assert out.strip() == first_three_passengers_display().to_string().strip()
    assert "e+" not in out and "e-" not in out


# --- numeric_summary -------------------------------------------------------


def test_numeric_summary_gives_describe_statistics_zeros_and_unique_counts():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS))

    assert isinstance(summary, pd.DataFrame)
    pd.testing.assert_frame_equal(summary, numbers_summary(), check_dtype=False)


def test_numeric_summary_ignores_boolean_datetime_and_string_columns():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS))

    assert list(summary.index) == ["visits", "price", "constant", "unrecorded"]


def test_numeric_summary_shows_only_the_requested_percentiles():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS), percentiles=[0.01, 0.99])

    assert list(summary.columns) == [
        "count",
        "mean",
        "std",
        "min",
        "1%",
        "99%",
        "max",
        "n_zeros",
        "n_unique",
        "skew",
        "n_outliers",
    ]
    # visits sorted 0 0 0 1 2 3 4 5 6 9: 99% at position 8.91 -> 6 + 0.91 * 3.
    assert summary.loc["visits", "1%"] == pytest.approx(0.0)
    assert summary.loc["visits", "99%"] == pytest.approx(8.73)
    # price sorted 0 0 1.5 2.5 2.5 4.5 6.5 8.5: 99% at 6.93 -> 6.5 + 0.93 * 2.
    assert summary.loc["price", "99%"] == pytest.approx(8.36)


def test_numeric_summary_with_no_numeric_columns_is_empty():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS).select("member", "joined", "city"))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary().columns)


def test_numeric_summary_with_no_rows_is_empty():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS).head(0))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary().columns)


def test_numeric_summary_on_single_row():
    summary = polars_eda.numeric_summary(pl.DataFrame(NUMBERS).head(1))

    nan = float("nan")
    expected = pd.DataFrame.from_dict(
        {
            "visits": [1, 0, nan, 0, 0, 0, 0, 0, 1, 1, nan, 0],
            "price": [1, 1.5, nan, 1.5, 1.5, 1.5, 1.5, 1.5, 0, 1, nan, 0],
            "constant": [1, 7, nan, 7, 7, 7, 7, 7, 0, 1, nan, 0],
            "unrecorded": [0, nan, nan, nan, nan, nan, nan, nan, 0, 0, nan, 0],
        },
        orient="index",
        columns=[
            "count",
            "mean",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "max",
            "n_zeros",
            "n_unique",
            "skew",
            "n_outliers",
        ],
    )
    pd.testing.assert_frame_equal(summary, expected, check_dtype=False)


@pytest.mark.parametrize("column", list(TAILS_SKEW))
def test_numeric_summary_skew_is_the_sample_skewness(column):
    summary = polars_eda.numeric_summary(pl.DataFrame(TAILS))

    assert summary.loc[column, "skew"] == pytest.approx(TAILS_SKEW[column], nan_ok=True)


@pytest.mark.parametrize("column", list(TAILS_OUTLIERS))
def test_numeric_summary_counts_values_beyond_one_and_a_half_interquartile_ranges(column):
    summary = polars_eda.numeric_summary(pl.DataFrame(TAILS))

    assert summary.loc[column, "n_outliers"] == TAILS_OUTLIERS[column]


def test_numeric_summary_displays_column_names_as_a_column_with_whole_counts_and_3_decimals(
    every_column_printed, capsys
):
    polars_eda.numeric_summary(pl.DataFrame(NUMBERS))

    out = capsys.readouterr().out
    assert out.strip() == numbers_display().to_string().strip()
    assert "e+" not in out and "e-" not in out


# --- level_counts ------------------------------------------------------------


def levels_of(table, column):
    """Read one column's (level, n, pct) rows from a level_counts table, in order."""
    rows = table[table["column"] == column]
    return list(zip(rows["level"], rows["n"], rows["pct"]))


def test_level_counts_keeps_top_n_levels_then_other():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "visits") == [("3", 4, 40.0), ("1", 3, 30.0), ("(other)", 3, 30.0)]


def test_level_counts_shows_missing_last_even_when_rarer_than_the_top_levels():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "colour")[-1] == ("(missing)", 1, 10.0)


def test_level_counts_tie_goes_to_value_that_sorts_first():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "colour") == [
        ("red", 4, 40.0),
        ("blue", 2, 20.0),
        ("(other)", 3, 30.0),
        ("(missing)", 1, 10.0),
    ]


def test_level_counts_shows_negative_zero_as_zero():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "score") == [
        ("0.0", 3, 30.0),
        ("1.5", 3, 30.0),
        ("(other)", 2, 20.0),
        ("(missing)", 2, 20.0),
    ]


def test_level_counts_shows_boolean_and_datetime_levels_as_text():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "member") == [("True", 7, 70.0), ("False", 3, 30.0)]
    assert levels_of(table, "joined") == [
        ("2024-01-01 00:00:00", 6, 60.0),
        ("2024-02-01 09:30:00", 3, 30.0),
        ("(missing)", 1, 10.0),
    ]


def test_level_counts_all_missing_column_has_one_missing_level():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    assert levels_of(table, "notes") == [("(missing)", 10, 100.0)]


def test_level_counts_gives_every_column_in_order_with_pcts_adding_up_to_100():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), top_n=2)

    pd.testing.assert_frame_equal(table, levels_top_2())
    assert table.groupby("column")["pct"].sum().tolist() == [100.0] * 6


def test_level_counts_shows_only_the_named_columns_in_the_order_given():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS), columns=["member", "visits"], top_n=2)

    assert table["column"].unique().tolist() == ["member", "visits"]


def test_level_counts_unknown_column_raises_naming_it():
    with pytest.raises(ValueError, match="'colur'"):
        polars_eda.level_counts(pl.DataFrame(LEVELS), columns=["colour", "colur"])


@pytest.mark.parametrize("label", ["(other)", "(missing)", "(all)", "(all rows)", "(rows)"])
@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical])
def test_level_counts_raises_on_a_value_that_is_a_reserved_label(label, dtype):
    df = pl.DataFrame({"size": [1, 2, 3], "colour": ["red", label, "blue"]}, schema_overrides={"colour": dtype})

    with pytest.raises(ValueError, match=re.escape(f"Column 'colour' holds the value '{label}'")):
        polars_eda.level_counts(df, top_n=1)


def test_level_counts_returns_a_pandas_dataframe():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS))

    assert isinstance(table, pd.DataFrame)


def test_level_counts_with_no_rows_is_empty():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS).head(0))

    pd.testing.assert_frame_equal(table, level_table([]))


def test_level_counts_on_single_row():
    table = polars_eda.level_counts(pl.DataFrame(LEVELS).head(1))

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


def test_level_counts_displays_the_table_rounded_to_3_decimals_with_no_index_column(every_column_printed, capsys):
    table = polars_eda.level_counts(pl.DataFrame(LEVELS).head(3))

    out = capsys.readouterr().out
    assert out.strip() == first_three_levels_display().to_string().strip()
    assert "e+" not in out and "e-" not in out
    assert table.loc[0, "pct"] == 2 / 3 * 100  # returned at full precision


# --- cross_table ---


def test_cross_table_counts_each_pair_of_levels_with_other_and_missing_on_both_sides():
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "colour", "size", percent=None, top_n=2)

    pd.testing.assert_frame_equal(table, colour_by_size_counts())


def test_cross_table_gives_percents_of_each_row_by_default():
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "colour", "size", top_n=2)

    pd.testing.assert_frame_equal(table, colour_by_size_row_pct())
    assert (table.drop(columns="(rows)").sum(axis=1) == 100).all()


def test_cross_table_column_percents_add_up_to_100_in_each_column():
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "colour", "size", percent="column", top_n=2)

    pd.testing.assert_frame_equal(table, colour_by_size_column_pct())
    assert table.drop(columns="(rows)").sum(axis=0).round(9).eq(100).all()


def test_cross_table_all_percents_add_up_to_100_over_the_whole_table():
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "colour", "size", percent="all", top_n=2)

    pd.testing.assert_frame_equal(table, colour_by_size_all_pct())
    assert table.drop(columns="(rows)").to_numpy().sum() == 100


def test_cross_table_keeps_the_row_count_apart_from_a_level_named_n():
    # "answer" is a y/n flag: n 2 and y 2 tie, so n (sorts first) comes first.
    df = pl.DataFrame({"group": ["x", "x", "x", "z"], "answer": ["n", "n", "y", "y"]})

    table = polars_eda.cross_table(df, "group", "answer", percent=None)

    pd.testing.assert_frame_equal(table, cross("group", ["n", "y"], [("x", 3, 2, 1), ("z", 1, 0, 1)]))
    assert list(table.columns) == ["(rows)", "n", "y"]


def test_cross_table_puts_a_numeric_column_with_many_values_into_buckets():
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "age", "colour", percent=None, top_n=2, n_buckets=2)

    pd.testing.assert_frame_equal(table, age_by_colour_counts())


@pytest.mark.parametrize(
    ("row", "column", "percent", "message"),
    [
        ("colour", "colur", "row", "'colur'"),  # an unknown column
        ("joined", "colour", "row", "'joined'"),  # a date column
        ("colour", "colour", "row", "'colour'"),  # the same column twice
        ("colour", "size", "rows", "'rows'"),  # an unknown percent
    ],
)
def test_cross_table_raises_naming_what_is_wrong(row, column, percent, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.cross_table(pl.DataFrame(CROSS), row, column, percent=percent)


@pytest.mark.parametrize("label", ["(rows)", "(other)"])
def test_cross_table_raises_on_a_column_value_that_is_a_reserved_label(label):
    df = pl.DataFrame({"size": ["S", "M", "L"], "colour": ["red", label, "blue"]})

    with pytest.raises(ValueError, match=re.escape(f"Column 'colour' holds the value '{label}'")):
        polars_eda.cross_table(df, "size", "colour")


def test_cross_table_shows_0_for_an_empty_bucket_even_as_percents():
    # x in 3 buckets leaves (1.0, 1.667] empty (see data/target.py); y's levels are 0 and 1.
    table = polars_eda.cross_table(pl.DataFrame(EMPTY_BUCKET), "x", "y", n_buckets=3)

    assert table.loc["(1.0, 1.667]"].tolist() == [0, 0.0, 0.0]
    assert table.loc["(1.667, 9.0]"].tolist() == pytest.approx([3, 200 / 3, 100 / 3])


def test_cross_table_with_no_rows_is_empty_with_only_the_row_count():
    table = polars_eda.cross_table(pl.DataFrame(CROSS).head(0), "colour", "age")

    expected = pd.DataFrame({"(rows)": pd.Series([], dtype="int64")}, index=pd.Index([], name="colour"))
    pd.testing.assert_frame_equal(table, expected)


def test_cross_table_displays_the_row_levels_as_a_column_rounded_to_3_decimals(every_column_printed, capsys):
    table = polars_eda.cross_table(pl.DataFrame(CROSS), "colour", "size", percent="column", top_n=2)

    out = capsys.readouterr().out
    assert out.strip() == colour_by_size_column_pct_display().to_string().strip()
    assert table.loc["red", "M"] == pytest.approx(100 / 3)  # returned indexed, at full precision


def test_cross_table_shows_every_row_and_column_whatever_the_display_limits(capsys):
    # 70 rows and 26 columns, under limits that would show 10 rows and 5
    # columns; the limits are the same after the call.
    limits = ("display.max_rows", 10, "display.min_rows", 4, "display.max_columns", 5)
    with pd.option_context(*limits, "display.expand_frame_repr", False):
        polars_eda.cross_table(pl.DataFrame(WIDE_CROSS), "row", "column", top_n=100)

        out = capsys.readouterr().out
        assert out.strip() == wide_cross_display().to_string().strip()
        assert [pd.get_option(name) for name in limits[::2]] == [10, 4, 5]


# --- similar_levels ----------------------------------------------------------


def similar_of(table, column):
    """Read one column's (shared_form, level, n) rows from a similar_levels table, in order."""
    rows = table[table["column"] == column]
    return list(zip(rows["shared_form"], rows["level"], rows["n"]))


def test_similar_levels_lists_levels_that_differ_by_case_spacing_or_punctuation_together():
    table = polars_eda.similar_levels(similar("polars"))

    assert isinstance(table, pd.DataFrame)
    pd.testing.assert_frame_equal(table, similar_found())


def test_similar_levels_leaves_out_levels_that_match_no_other_level():
    table = polars_eda.similar_levels(similar("polars"))

    assert not {"E-mail", "email", "Podcast", "Plus"} & set(table["level"])


def test_similar_levels_orders_groups_by_total_rows_then_levels_by_n_with_ties_by_text():
    table = polars_eda.similar_levels(similar("polars"))

    assert similar_of(table, "source") == [
        ("web search", "Web Search", 3),
        ("web search", "web-search", 2),
        ("web search", "WEB_SEARCH ", 1),
        ("friend", " Friend", 1),
        ("friend", "friend", 1),
        ("social media", "Social  Media", 1),
        ("social media", "social media", 1),
    ]


def test_similar_levels_breaks_a_tie_on_rows_by_the_earlier_column():
    table = polars_eda.similar_levels(pl.DataFrame(SIMILAR_TIES))

    pd.testing.assert_frame_equal(table, similar_ties_found())


def test_similar_levels_keeps_the_largest_whole_groups_up_to_n_rows_and_says_how_many(capsys):
    table = polars_eda.similar_levels(similar("polars"), n=6)

    # basic (2 rows) and web search (3 rows) fit in 6; pro (2 more) would not.
    pd.testing.assert_frame_equal(table, similar_found().head(5))
    assert capsys.readouterr().out.startswith("2 of 5 groups of similar levels are shown, the largest first.\n")


def test_similar_levels_keeps_the_largest_group_even_when_it_has_more_than_n_rows(capsys):
    table = polars_eda.similar_levels(similar("polars"), n=1)

    pd.testing.assert_frame_equal(table, similar_found().head(2))
    assert capsys.readouterr().out.startswith("1 of 5 groups of similar levels are shown, the largest first.\n")


def test_similar_levels_with_nothing_left_out_prints_no_line(every_column_printed, capsys):
    table = polars_eda.similar_levels(similar("polars"), n=11)

    pd.testing.assert_frame_equal(table, similar_found())
    assert capsys.readouterr().out.strip() == similar_found().to_string().strip()


def test_similar_levels_works_on_enum_and_boolean_columns_and_ignores_missing_values():
    table = polars_eda.similar_levels(similar("polars"), columns=["plan", "member", "notes"])

    assert table["column"].unique().tolist() == ["plan"]
    assert similar_of(table, "plan") == [
        ("basic", "Basic", 6),
        ("basic", "basic", 1),
        ("pro", "Pro", 4),
        ("pro", "pro.", 1),
    ]


def test_similar_levels_works_on_a_categorical_column():
    df = similar("polars").with_columns(pl.col("source").cast(pl.Categorical))

    table = polars_eda.similar_levels(df, columns=["source"])

    assert similar_of(table, "source")[:3] == [
        ("web search", "Web Search", 3),
        ("web search", "web-search", 2),
        ("web search", "WEB_SEARCH ", 1),
    ]


def test_similar_levels_checks_only_the_named_columns():
    table = polars_eda.similar_levels(similar("polars"), columns=["source"])

    assert table["column"].unique().tolist() == ["source"]
    assert len(table) == 7


@pytest.mark.parametrize(
    ("column", "message"),
    [("sourc", "'sourc' is not in the DataFrame"), ("visits", "'visits' is not a categorical column")],
)
def test_similar_levels_unknown_or_not_categorical_column_raises_naming_it(column, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.similar_levels(similar("polars"), columns=["source", column])


def test_similar_levels_with_nothing_found_prints_so_and_returns_an_empty_table(capsys):
    table = polars_eda.similar_levels(similar("polars"), columns=["member", "notes"])

    assert capsys.readouterr().out == "No column has similar levels.\n"
    pd.testing.assert_frame_equal(table, similar_table([]))


def test_similar_levels_with_no_rows_finds_nothing():
    table = polars_eda.similar_levels(similar("polars").head(0))

    pd.testing.assert_frame_equal(table, similar_table([]))


def test_similar_levels_does_not_change_the_data():
    df = similar("polars")
    before = df.clone()

    polars_eda.similar_levels(df)

    assert df.equals(before)


def test_similar_levels_displays_the_table_with_no_index_column_added(every_column_printed, capsys):
    polars_eda.similar_levels(similar("polars"))

    assert capsys.readouterr().out.strip() == similar_found().to_string().strip()
