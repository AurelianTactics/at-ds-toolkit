"""Parity tests for overview and duplicate_keys.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


def pandas_overview_facts(out):
    """Read rows, columns, duplicate rows and non-missing counts from the pandas overview."""
    non_missing = {
        name: int(count)
        for name, count in re.findall(r"^\s*\d+\s+(\S+)\s+(\d+) non-null", out, re.MULTILINE)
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
    non_missing = {
        name: int(re.search(rf"^{name}\s.*\s(\d+)$", out, re.MULTILINE).group(1))
        for name in column_names
    }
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
