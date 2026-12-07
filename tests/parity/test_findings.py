"""Parity tests for findings.

The same hand-built data fed to both packages gives the same table, detail
included. The one part of a detail that differs is the line of code of a few
distinct values finding, written in each package's own library: it is
rewritten from polars to pandas before the tables are compared.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

POLARS_LINE = r'df = df\.with_columns\(pl\.col\("(.+)"\)\.cast\(pl\.String\)\)'
PANDAS_LINE = r'df["\1"] = df["\1"].astype("category")'


def with_pandas_lines(table):
    """Return the polars findings table with each polars line of code written as the pandas line."""
    return table.assign(detail=table["detail"].str.replace(POLARS_LINE, PANDAS_LINE, regex=True))


def test_with_pandas_lines_rewrites_the_polars_line():
    polars_detail = "3 distinct values; ...: df = df.with_columns(pl.col(\"rating\").cast(pl.String))"
    table = pd.DataFrame({"detail": [polars_detail]}, dtype="object")

    assert with_pandas_lines(table)["detail"][0] == (
        "3 distinct values; ...: df[\"rating\"] = df[\"rating\"].astype(\"category\")"
    )


@pytest.mark.parametrize(
    ("frame", "options"),
    [
        ("leakage", {"target": "churned"}),
        ("leakage", {"target": "churned", "leakage_auc": 0.93, "leakage_cramers_v": 0.89}),
        ("far_levels", {"target": "churned"}),
        ("far_levels", {"target": "churned", "min_level_rows": 99, "level_ratio": 1.5, "top_n": 2}),
        ("constant", {}),
        ("near_constant", {}),
        ("near_constant", {"near_constant_pct": 98}),
        ("constant_dates", {}),  # pandas datetimes at midnight, polars Date columns
        ("mostly_missing", {}),
        ("mostly_missing", {"mostly_missing_pct": 40}),
        ("planted_sentinels", {}),  # an integer, a float with NaN, a string and a category column
        ("planted_sentinels", {"sentinels": [0, " N/A"]}),
        ("few_distinct", {}),
        ("few_distinct", {"max_distinct": 9}),
        ("similar_levels", {}),
        ("duplicate_columns", {}),  # an integer and a float, strings, booleans and dates
        ("strong_correlation", {}),
        ("strong_correlation", {"min_correlation": 0.85}),
        ("missing_together", {}),
        ("missing_together", {"min_missing_together": 0.85}),
        ("nothing_to_find", {}),
        ("all_missing_column", {}),
        ("empty", {}),
        ("churn", {}),  # the demo notebooks' data
        ("churn", {"target": "churned"}),
    ],
)
def test_findings_parity(frame, options, request):
    expected = pandas_eda.findings(request.getfixturevalue(f"{frame}_pd"), **options)

    table = polars_eda.findings(request.getfixturevalue(f"{frame}_pl"), **options)

    pd.testing.assert_frame_equal(with_pandas_lines(table), expected)
