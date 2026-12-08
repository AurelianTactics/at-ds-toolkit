"""Parity tests for findings.

The same hand-built data fed to both packages gives the same table, detail
included. The one part of a detail that differs is the line of code of a few
distinct values finding, written in each package's own library: it is
rewritten from polars to pandas before the tables are compared.
"""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data.findings import (
    ALL_MISSING_COLUMN,
    CONSTANT,
    DUPLICATE_COLUMNS,
    FAR_LEVELS,
    FEW_DISTINCT,
    LEAKAGE,
    MISSING_TOGETHER,
    MOSTLY_MISSING,
    NEAR_CONSTANT,
    NOTHING_TO_FIND,
    SIMILAR_LEVELS,
    STRONG_CORRELATION,
    constant_dates,
    planted_sentinels,
)

POLARS_LINE = r'df = df\.with_columns\(pl\.col\("(.+)"\)\.cast\(pl\.String\)\)'
PANDAS_LINE = r'df["\1"] = df["\1"].astype("category")'


def with_pandas_lines(table):
    """Return the polars findings table with each polars line of code written as the pandas line."""
    return table.assign(detail=table["detail"].str.replace(POLARS_LINE, PANDAS_LINE, regex=True))


def test_with_pandas_lines_rewrites_the_polars_line():
    polars_detail = '3 distinct values; ...: df = df.with_columns(pl.col("rating").cast(pl.String))'
    table = pd.DataFrame({"detail": [polars_detail]}, dtype="object")

    assert with_pandas_lines(table)["detail"][0] == (
        '3 distinct values; ...: df["rating"] = df["rating"].astype("category")'
    )


def frame(data, library):
    """Build a frame of data for library ("pandas" or "polars") and return it.

    data is a dict of tests/data/findings.py, made into a frame as it is, or a
    named function of that module, which builds the frame for the library.
    """
    if callable(data):
        return data(library)
    if library == "pandas":
        return pd.DataFrame(data)
    return pl.DataFrame(data)


@pytest.mark.parametrize(
    ("data", "options"),
    [
        pytest.param(LEAKAGE, {"target": "churned"}, id="leakage"),
        pytest.param(
            LEAKAGE,
            {"target": "churned", "leakage_auc": 0.93, "leakage_cramers_v": 0.89},
            id="leakage, leakage_auc and leakage_cramers_v",
        ),
        pytest.param(FAR_LEVELS, {"target": "churned"}, id="far_levels"),
        pytest.param(
            FAR_LEVELS,
            {"target": "churned", "min_level_rows": 99, "level_ratio": 1.5, "top_n": 2},
            id="far_levels, min_level_rows, level_ratio and top_n",
        ),
        pytest.param(CONSTANT, {}, id="constant"),
        pytest.param(NEAR_CONSTANT, {}, id="near_constant"),
        pytest.param(NEAR_CONSTANT, {"near_constant_pct": 98}, id="near_constant, near_constant_pct"),
        pytest.param(constant_dates, {}, id="constant_dates"),  # pandas datetimes at midnight, polars Date columns
        pytest.param(MOSTLY_MISSING, {}, id="mostly_missing"),
        pytest.param(MOSTLY_MISSING, {"mostly_missing_pct": 40}, id="mostly_missing, mostly_missing_pct"),
        # an integer, a float with NaN, a string and a category column
        pytest.param(planted_sentinels, {}, id="planted_sentinels"),
        pytest.param(planted_sentinels, {"sentinels": [0, " N/A"]}, id="planted_sentinels, sentinels"),
        pytest.param(FEW_DISTINCT, {}, id="few_distinct"),
        pytest.param(FEW_DISTINCT, {"max_distinct": 9}, id="few_distinct, max_distinct"),
        pytest.param(SIMILAR_LEVELS, {}, id="similar_levels"),
        # an integer and a float, strings, booleans and dates
        pytest.param(DUPLICATE_COLUMNS, {}, id="duplicate_columns"),
        pytest.param(STRONG_CORRELATION, {}, id="strong_correlation"),
        pytest.param(STRONG_CORRELATION, {"min_correlation": 0.85}, id="strong_correlation, min_correlation"),
        pytest.param(MISSING_TOGETHER, {}, id="missing_together"),
        pytest.param(MISSING_TOGETHER, {"min_missing_together": 0.85}, id="missing_together, min_missing_together"),
        pytest.param(NOTHING_TO_FIND, {}, id="nothing_to_find"),
        pytest.param(ALL_MISSING_COLUMN, {}, id="all_missing_column"),
    ],
)
def test_findings_parity(data, options):
    expected = pandas_eda.findings(frame(data, "pandas"), **options)

    table = polars_eda.findings(frame(data, "polars"), **options)

    pd.testing.assert_frame_equal(with_pandas_lines(table), expected)


def test_findings_parity_with_no_rows(empty_pd, empty_pl):
    expected = pandas_eda.findings(empty_pd)

    table = polars_eda.findings(empty_pl)

    pd.testing.assert_frame_equal(with_pandas_lines(table), expected)


@pytest.mark.parametrize("options", [{}, {"target": "churned"}], ids=["no target", "target churned"])
def test_findings_parity_on_the_demo_data(options, churn_pd, churn_pl):
    expected = pandas_eda.findings(churn_pd, **options)

    table = polars_eda.findings(churn_pl, **options)

    pd.testing.assert_frame_equal(with_pandas_lines(table), expected)
