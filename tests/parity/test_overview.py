"""Parity tests for overview, duplicate_keys, guess_column_kinds, settings_from_guess, quick_models_data and downcast.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import re

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data.overview import MODELS_DATA_CASES, MODELS_DATA_KINDS, SETTINGS_CASES, kinds_table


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


@pytest.mark.parametrize("frame", ["people", "empty", "single_row", "numbers", "sentinels"])
def test_overview_parity(frame, request, capsys):
    pandas_eda.overview(request.getfixturevalue(f"{frame}_pd"))
    expected = pandas_overview_facts(capsys.readouterr().out)

    df = request.getfixturevalue(f"{frame}_pl")
    polars_eda.overview(df)
    facts = polars_overview_facts(capsys.readouterr().out, df.columns)

    assert facts == expected


# --- duplicate_keys ---


@pytest.mark.parametrize(
    ("frame", "columns", "options"),
    [
        ("orders", ["customer"], {}),
        ("orders", ["customer", "day"], {}),  # day has a missing value, so pandas stores floats
        ("orders", ["customer"], {"top_n": 1}),
        ("codes", ["code"], {}),  # ties sorted as text, not as numbers
        ("people", ["fare"], {}),  # a null and a NaN, both left out
        ("people", ["name", "age"], {}),
        ("empty", ["name"], {}),
        ("single_row", ["name", "survived"], {}),
        ("churn", ["customer_id"], {}),  # the demo notebooks' key
        ("signups", ["signed_up"], {}),  # a key of dates (polars Date), one missing
        ("churn", ["customer_id", "signup_date"], {}),  # a key with dates and times (polars Datetime)
    ],
)
def test_duplicate_keys_parity(frame, columns, options, request, capsys):
    expected = pandas_eda.duplicate_keys(request.getfixturevalue(f"{frame}_pd"), columns, **options)
    expected_out = capsys.readouterr().out

    actual = polars_eda.duplicate_keys(request.getfixturevalue(f"{frame}_pl"), columns, **options)
    actual_out = capsys.readouterr().out

    pd.testing.assert_frame_equal(actual, expected)
    assert actual_out == expected_out


# --- guess_column_kinds ---


@pytest.mark.parametrize(
    ("frame", "options"),
    [
        ("kinds", {}),  # one column per kind, each side of each threshold
        ("kinds", {"min_words": 9, "min_distinct_pct": 90}),
        ("spaced", {"min_words": 6}),  # runs of spaces make no empty words
        ("key_with_a_gap", {}),  # an integer column with a missing value: floats in pandas
        ("people", {}),  # a null and a NaN, a boolean, an all-missing column
        ("empty", {}),
        ("churn", {}),  # the demo data, before the PII screen
    ],
)
def test_guess_column_kinds_parity(frame, options, request, capsys):
    expected = pandas_eda.guess_column_kinds(request.getfixturevalue(f"{frame}_pd"), **options)
    expected_out = capsys.readouterr().out

    actual = polars_eda.guess_column_kinds(request.getfixturevalue(f"{frame}_pl"), **options)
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
def test_quick_models_data_parity(models_data_pd, models_data_pl, arguments):
    # max_rows is over the dataset's six rows, so the polars version takes no sample.
    expected = pandas_eda.quick_models_data(models_data_pd, kinds_table(MODELS_DATA_KINDS), **arguments)

    actual = polars_eda.quick_models_data(models_data_pl, kinds_table(MODELS_DATA_KINDS), **arguments)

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
    ("frame", "options"),
    [
        ("downcast", {}),  # one column per rule, each side of each threshold
        ("downcast", {"max_distinct_pct": 60}),
        ("nullable_integers", {}),  # pandas' nullable Int64, polars Int64 with a null
        ("people", {}),  # a null and a NaN, a boolean, an all-missing column
        ("empty", {}),
        ("single_row", {}),
    ],
)
def test_downcast_parity_same_values_and_same_missing_rows(frame, options, request):
    # The dtypes may differ (pandas holds an integer column with missing
    # values as floats and leaves it alone), so only values are compared.
    expected = pandas_eda.downcast(request.getfixturevalue(f"{frame}_pd"), **options)

    actual = polars_eda.downcast(request.getfixturevalue(f"{frame}_pl"), **options)

    assert actual.columns == list(expected.columns)
    for name in actual.columns:
        assert polars_missing_rows_and_values(actual[name]) == pandas_missing_rows_and_values(expected[name]), name
