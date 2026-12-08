"""Parity tests for overview, duplicate_keys, guess_column_kinds, settings_from_guess, quick_models_data and downcast.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import re

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.dates import signups
from data.missing import SENTINELS
from data.overview import (
    CODES,
    KEY_WITH_A_GAP,
    MODELS_DATA_CASES,
    MODELS_DATA_KINDS,
    ORDERS,
    PEOPLE,
    SETTINGS_CASES,
    SPACED,
    downcast,
    empty,
    kinds_frame,
    kinds_table,
    models_data,
    nullable_integers,
    single_row,
)
from data.summaries import NUMBERS


def pandas_overview_facts(out):
    """Read rows, columns, duplicate rows and non-missing counts from the pandas overview."""
    non_missing = {
        name: int(count) for name, count in re.findall(r"^\s*\d+\s+(\S+)\s+(\d+) non-null", out, re.MULTILINE)
    }
    return {
        "rows": int(re.search(r"(\d+) entries", out).group(1)),
        "columns": int(re.search(r"total (\d+) columns", out).group(1)),
        "duplicate rows": int(re.search(r"Duplicate rows: (\d+)", out).group(1)),
        "non-missing": non_missing,
    }


def polars_overview_facts(out, column_names):
    """Read rows, columns, duplicate rows and non-missing counts from the polars overview."""
    # Each column's line is its name, its dtype (which may hold spaces), then the count.
    non_missing = {name: int(re.search(rf"^{name}\s.*\s(\d+)$", out, re.MULTILINE).group(1)) for name in column_names}
    return {
        "rows": int(re.search(r"Rows: (\d+)", out).group(1)),
        "columns": int(re.search(r"Columns: (\d+)", out).group(1)),
        "duplicate rows": int(re.search(r"Duplicate rows: (\d+)", out).group(1)),
        "non-missing": non_missing,
    }


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(PEOPLE, id="people"),
        pytest.param(empty, id="empty"),
        pytest.param(single_row, id="single_row"),
    ],
)
def test_overview_parity(data, capsys):
    pandas_eda.overview(frame(data, "pandas"))
    expected = pandas_overview_facts(capsys.readouterr().out)

    df = frame(data, "polars")
    polars_eda.overview(df)
    facts = polars_overview_facts(capsys.readouterr().out, df.columns)

    assert facts == expected


def test_overview_parity_on_numbers(capsys):
    pandas_eda.overview(frame(NUMBERS, "pandas"))
    expected = pandas_overview_facts(capsys.readouterr().out)

    df = frame(NUMBERS, "polars")
    polars_eda.overview(df)
    facts = polars_overview_facts(capsys.readouterr().out, df.columns)

    assert facts == expected


def test_overview_parity_on_sentinels(capsys):
    pandas_eda.overview(frame(SENTINELS, "pandas"))
    expected = pandas_overview_facts(capsys.readouterr().out)

    df = frame(SENTINELS, "polars")
    polars_eda.overview(df)
    facts = polars_overview_facts(capsys.readouterr().out, df.columns)

    assert facts == expected


# --- duplicate_keys ---


@pytest.mark.parametrize(
    ("data", "columns", "options"),
    [
        pytest.param(ORDERS, ["customer"], {}, id="orders by customer"),
        # day has a missing value, so pandas stores floats
        pytest.param(ORDERS, ["customer", "day"], {}, id="orders by customer and day"),
        pytest.param(ORDERS, ["customer"], {"top_n": 1}, id="orders by customer, top_n"),
        pytest.param(CODES, ["code"], {}, id="codes by code"),  # ties sorted as text, not as numbers
        pytest.param(PEOPLE, ["fare"], {}, id="people by fare"),  # a null and a NaN, both left out
        pytest.param(PEOPLE, ["name", "age"], {}, id="people by name and age"),
        pytest.param(empty, ["name"], {}, id="empty by name"),
        pytest.param(single_row, ["name", "survived"], {}, id="single_row by name and survived"),
    ],
)
def test_duplicate_keys_parity(data, columns, options, capsys):
    expected = pandas_eda.duplicate_keys(frame(data, "pandas"), columns, **options)
    expected_out = capsys.readouterr().out

    actual = polars_eda.duplicate_keys(frame(data, "polars"), columns, **options)
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(["customer_id"], id="by customer_id"),  # the demo notebooks' key
        # a key with dates and times (polars Datetime)
        pytest.param(["customer_id", "signup_date"], id="by customer_id and signup_date"),
    ],
)
def test_duplicate_keys_parity_on_the_demo_data(columns, churn_pd, churn_pl, capsys):
    expected = pandas_eda.duplicate_keys(churn_pd, columns)
    expected_out = capsys.readouterr().out

    actual = polars_eda.duplicate_keys(churn_pl, columns)
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


def test_duplicate_keys_parity_on_signups(capsys):
    # A key of dates (polars Date), one missing.
    expected = pandas_eda.duplicate_keys(frame(signups, "pandas"), ["signed_up"])
    expected_out = capsys.readouterr().out

    actual = polars_eda.duplicate_keys(frame(signups, "polars"), ["signed_up"])
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


# --- guess_column_kinds ---


@pytest.mark.parametrize(
    ("data", "options"),
    [
        pytest.param(kinds_frame, {}, id="kinds"),  # one column per kind, each side of each threshold
        pytest.param(kinds_frame, {"min_words": 9, "min_distinct_pct": 90}, id="kinds, min_words and min_distinct_pct"),
        pytest.param(SPACED, {"min_words": 6}, id="spaced, min_words"),  # runs of spaces make no empty words
        # an integer column with a missing value: floats in pandas
        pytest.param(KEY_WITH_A_GAP, {}, id="key_with_a_gap"),
        pytest.param(PEOPLE, {}, id="people"),  # a null and a NaN, a boolean, an all-missing column
        pytest.param(empty, {}, id="empty"),
    ],
)
def test_guess_column_kinds_parity(data, options, capsys):
    expected = pandas_eda.guess_column_kinds(frame(data, "pandas"), **options)
    expected_out = capsys.readouterr().out

    actual = polars_eda.guess_column_kinds(frame(data, "polars"), **options)
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


def test_guess_column_kinds_parity_on_the_demo_data(churn_pd, churn_pl, capsys):
    # The demo data, before the PII screen.
    expected = pandas_eda.guess_column_kinds(churn_pd)
    expected_out = capsys.readouterr().out

    actual = polars_eda.guess_column_kinds(churn_pl)
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


def test_guess_column_kinds_parity_on_the_demo_data_after_the_pii_screen(churn_pd, churn_pl):
    pii_columns = ["full_name", "email", "phone", "dob", "contact"]
    expected = pandas_eda.guess_column_kinds(pandas_eda.screen_pii(churn_pd, pii_columns))

    actual = polars_eda.guess_column_kinds(polars_eda.screen_pii(churn_pl, pii_columns))

    pd.testing.assert_frame_equal(actual, expected)


# --- settings_from_guess ---


@pytest.mark.parametrize(
    ("kinds", "settings"),
    [(case[1], case[2]) for case in SETTINGS_CASES],
    ids=[case[0] for case in SETTINGS_CASES],
)
def test_settings_from_guess_parity(kinds, settings, capsys):
    expected = pandas_eda.settings_from_guess(kinds_table(kinds), **settings)
    expected_out = capsys.readouterr().out

    actual = polars_eda.settings_from_guess(kinds_table(kinds), **settings)
    actual_out = capsys.readouterr().out

    assert actual == expected
    assert actual_out == expected_out


# --- quick_models_data ---


@pytest.mark.parametrize(
    "arguments", [case[1] for case in MODELS_DATA_CASES], ids=[case[0] for case in MODELS_DATA_CASES]
)
def test_quick_models_data_parity(arguments):
    # max_rows is over the dataset's six rows, so the polars version takes no sample.
    expected = pandas_eda.quick_models_data(frame(models_data, "pandas"), kinds_table(MODELS_DATA_KINDS), **arguments)

    actual = polars_eda.quick_models_data(frame(models_data, "polars"), kinds_table(MODELS_DATA_KINDS), **arguments)

    pd.testing.assert_frame_equal(actual, expected)


# --- downcast ---


def pandas_missing_rows_and_values(column: pd.Series) -> tuple[list[bool], list]:
    """Which rows of a pandas column are missing, and its non-missing values in row order."""
    return column.isna().tolist(), column.dropna().tolist()


def polars_missing_rows_and_values(column: pl.Series) -> tuple[list[bool], list]:
    """Which rows of a polars column are missing, and its non-missing values in row order.

    As in pandas, NaN counts as missing, and dates are read as datetimes.
    """
    if column.dtype == pl.Date:
        column = column.cast(pl.Datetime("ns"))
    missing = column.is_null()
    if column.dtype.is_float():
        missing = missing | column.is_nan()
    return missing.to_list(), column.filter(~missing).to_list()


@pytest.mark.parametrize(
    ("data", "options"),
    [
        pytest.param(downcast, {}, id="downcast"),  # one column per rule, each side of each threshold
        pytest.param(downcast, {"max_distinct_pct": 60}, id="downcast, max_distinct_pct"),
        # pandas' nullable Int64, polars Int64 with a null
        pytest.param(nullable_integers, {}, id="nullable_integers"),
        pytest.param(PEOPLE, {}, id="people"),  # a null and a NaN, a boolean, an all-missing column
        pytest.param(empty, {}, id="empty"),
        pytest.param(single_row, {}, id="single_row"),
    ],
)
def test_downcast_parity_same_values_and_same_missing_rows(data, options):
    # The dtypes may differ (pandas holds an integer column with missing
    # values as floats and leaves it alone), so only values are compared.
    expected = pandas_eda.downcast(frame(data, "pandas"), **options)

    actual = polars_eda.downcast(frame(data, "polars"), **options)

    assert actual.columns == list(expected.columns)
    for name in actual.columns:
        assert polars_missing_rows_and_values(actual[name]) == pandas_missing_rows_and_values(expected[name]), name
