"""Parity tests for overview.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance.
"""

import re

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
