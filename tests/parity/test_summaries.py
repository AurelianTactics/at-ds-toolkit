"""Parity tests for categorical_summary and numeric_summary.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.overview import PEOPLE, empty
from data.summaries import (
    CROSS,
    HUGE,
    HUGE_OVERFLOW,
    LEVELS,
    NUMBERS,
    RARE,
    SIMILAR_TIES,
    TAILS,
    passengers,
    shirts,
    similar,
)
from data.target import EMPTY_BUCKET

# --- categorical_summary ---


def test_categorical_summary_parity_on_passengers():
    expected = pandas_eda.categorical_summary(frame(passengers, "pandas"))
    actual = polars_eda.categorical_summary(frame(passengers, "polars"))

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_on_people():
    expected = pandas_eda.categorical_summary(frame(PEOPLE, "pandas"))
    actual = polars_eda.categorical_summary(frame(PEOPLE, "polars"))

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_on_a_tie_in_a_category_column():
    expected = pandas_eda.categorical_summary(frame(shirts, "pandas"))
    actual = polars_eda.categorical_summary(frame(shirts, "polars"))

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_on_rare_levels():
    expected = pandas_eda.categorical_summary(frame(RARE, "pandas"))
    actual = polars_eda.categorical_summary(frame(RARE, "polars"))

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_with_a_chosen_rare_pct():
    expected = pandas_eda.categorical_summary(frame(similar, "pandas"), rare_pct=10)
    actual = polars_eda.categorical_summary(frame(similar, "polars"), rare_pct=10)

    pd.testing.assert_frame_equal(actual, expected)


def test_categorical_summary_parity_with_no_rows():
    expected = pandas_eda.categorical_summary(frame(empty, "pandas"))
    actual = polars_eda.categorical_summary(frame(empty, "polars"))

    pd.testing.assert_frame_equal(actual, expected)


# --- numeric_summary ---------------------------------------------------------


@pytest.mark.parametrize("percentiles", [None, [0.99, 0.01, 0.5], [0.025, 1 / 3]])
def test_numeric_summary_parity(percentiles):
    expected = pandas_eda.numeric_summary(frame(NUMBERS, "pandas"), percentiles=percentiles)

    summary = polars_eda.numeric_summary(frame(NUMBERS, "polars"), percentiles=percentiles)

    pd.testing.assert_frame_equal(summary, expected)


def test_numeric_summary_parity_on_skew_and_outliers():
    expected = pandas_eda.numeric_summary(frame(TAILS, "pandas"))

    summary = polars_eda.numeric_summary(frame(TAILS, "polars"))

    pd.testing.assert_frame_equal(summary, expected)


def test_numeric_summary_parity_on_single_row():
    expected = pandas_eda.numeric_summary(frame(NUMBERS, "pandas").head(1))

    summary = polars_eda.numeric_summary(frame(NUMBERS, "polars").head(1))

    pd.testing.assert_frame_equal(summary, expected)


def test_numeric_summary_parity_with_no_rows():
    expected = pandas_eda.numeric_summary(frame(NUMBERS, "pandas").head(0))

    summary = polars_eda.numeric_summary(frame(NUMBERS, "polars").head(0))

    pd.testing.assert_frame_equal(summary, expected)


# --- level_counts ------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "options"),
    [
        pytest.param(LEVELS, {}, id="levels"),
        pytest.param(LEVELS, {"top_n": 2}, id="levels, top_n"),
        # a category column and an all-missing column
        pytest.param(passengers, {"top_n": 3}, id="passengers, top_n"),
        pytest.param(NUMBERS, {}, id="numbers"),  # null and NaN, an all-missing float column
    ],
)
def test_level_counts_parity(data, options):
    expected = pandas_eda.level_counts(frame(data, "pandas"), **options)

    table = polars_eda.level_counts(frame(data, "polars"), **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data: dates, "" sentinels, integers with missing values.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="no options"),
        pytest.param({"top_n": 3, "columns": ["plan", "income", "dob", "autopay"]}, id="top_n, columns"),
    ],
)
def test_level_counts_parity_on_the_demo_data(options, churn_pd, churn_pl):
    expected = pandas_eda.level_counts(churn_pd, **options)

    table = polars_eda.level_counts(churn_pl, **options)

    pd.testing.assert_frame_equal(table, expected)


def test_level_counts_parity_on_a_single_row():
    expected = pandas_eda.level_counts(frame(LEVELS, "pandas").head(1))

    table = polars_eda.level_counts(frame(LEVELS, "polars").head(1))

    pd.testing.assert_frame_equal(table, expected)


def test_level_counts_parity_with_no_rows():
    expected = pandas_eda.level_counts(frame(LEVELS, "pandas").head(0))

    table = polars_eda.level_counts(frame(LEVELS, "polars").head(0))

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("label", ["(other)", "(missing)", "(all)", "(all rows)", "(rows)"])
def test_level_counts_parity_on_a_value_that_is_a_reserved_label(label):
    data = {"size": [1, 2, 3], "colour": ["red", label, "blue"]}

    with pytest.raises(ValueError) as expected:
        pandas_eda.level_counts(frame(data, "pandas"))
    with pytest.raises(ValueError) as raised:
        polars_eda.level_counts(frame(data, "polars"))

    assert str(raised.value) == str(expected.value)


# --- cross_table -------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "row", "column", "options"),
    [
        pytest.param(CROSS, "colour", "size", {"top_n": 2}, id="cross colour by size, top_n"),
        pytest.param(
            CROSS, "colour", "size", {"top_n": 2, "percent": "column"}, id="cross colour by size, top_n, percent"
        ),
        pytest.param(
            CROSS,
            "age",
            "colour",
            {"top_n": 2, "n_buckets": 2, "percent": "all"},
            id="cross age by colour, top_n, n_buckets, percent",
        ),
        pytest.param(CROSS, "size", "age", {"percent": None}, id="cross size by age, percent"),
        # a bucket with no rows
        pytest.param(EMPTY_BUCKET, "x", "y", {"n_buckets": 3}, id="empty_bucket x by y, n_buckets"),
        # null and NaN, an all-missing float column
        pytest.param(NUMBERS, "price", "unrecorded", {}, id="numbers price by unrecorded"),
        pytest.param(NUMBERS, "city", "visits", {"n_buckets": 3}, id="numbers city by visits, n_buckets"),
        # bucket edges whose labels overflow to inf: two buckets of one label make one level
        pytest.param(
            HUGE,
            "size",
            "colour",
            {"n_buckets": 2},
            id="huge size by colour, n_buckets",
            marks=pytest.mark.filterwarnings(HUGE_OVERFLOW),
        ),
    ],
)
def test_cross_table_parity(data, row, column, options):
    expected = pandas_eda.cross_table(frame(data, "pandas"), row, column, **options)

    table = polars_eda.cross_table(frame(data, "polars"), row, column, **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data: "" sentinels, integers with missing values, booleans.
@pytest.mark.parametrize(
    ("row", "column", "options"),
    [
        pytest.param("plan", "churned", {}, id="plan by churned"),
        pytest.param(
            "referral_source",
            "income",
            {"top_n": 5, "n_buckets": 4, "percent": "column"},
            id="referral_source by income, top_n, n_buckets, percent",
        ),
        pytest.param("autopay", "tenure_months", {"percent": "all"}, id="autopay by tenure_months, percent"),
    ],
)
def test_cross_table_parity_on_the_demo_data(row, column, options, churn_pd, churn_pl):
    expected = pandas_eda.cross_table(churn_pd, row, column, **options)

    table = polars_eda.cross_table(churn_pl, row, column, **options)

    pd.testing.assert_frame_equal(table, expected)


def test_cross_table_parity_across_a_y_n_column():
    # A level named "n" gets its own column, apart from the row count, in both packages.
    yes_no = {"group": ["x", "x", "x", "z"], "answer": ["n", "n", "y", "y"]}
    expected = pandas_eda.cross_table(frame(yes_no, "pandas"), "group", "answer")

    table = polars_eda.cross_table(frame(yes_no, "polars"), "group", "answer")

    pd.testing.assert_frame_equal(table, expected)
    assert list(table.columns) == ["(rows)", "n", "y"]


def test_cross_table_parity_with_no_rows():
    expected = pandas_eda.cross_table(frame(CROSS, "pandas").head(0), "colour", "size")

    table = polars_eda.cross_table(frame(CROSS, "polars").head(0), "colour", "size")

    pd.testing.assert_frame_equal(table, expected)


# --- similar_levels ----------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "options"),
    [
        # a category column, a boolean column, an all-missing column
        pytest.param(similar, {}, id="similar"),
        pytest.param(similar, {"columns": ["member", "notes"]}, id="similar, columns"),  # nothing found
        pytest.param(similar, {"n": 6}, id="similar, groups left out"),
        pytest.param(similar, {"n": 1}, id="similar, first group larger than n"),
        pytest.param(SIMILAR_TIES, {}, id="ties across two columns"),
        pytest.param(SIMILAR_TIES, {"columns": ["second", "first"]}, id="ties, columns in another order"),
        pytest.param(passengers, {}, id="passengers"),
    ],
)
def test_similar_levels_parity(data, options, capsys):
    expected = pandas_eda.similar_levels(frame(data, "pandas"), **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.similar_levels(frame(data, "polars"), **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# The demo notebooks' data: referral_source's levels are written several ways.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="no options"),
        pytest.param({"columns": ["referral_source"]}, id="columns"),
        pytest.param({"n": 10}, id="groups left out"),
    ],
)
def test_similar_levels_parity_on_the_demo_data(options, churn_pd, churn_pl, capsys):
    expected = pandas_eda.similar_levels(churn_pd, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.similar_levels(churn_pl, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


def test_similar_levels_parity_with_no_rows():
    expected = pandas_eda.similar_levels(frame(similar, "pandas").head(0))

    table = polars_eda.similar_levels(frame(similar, "polars").head(0))

    pd.testing.assert_frame_equal(table, expected)
