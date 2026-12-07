"""Tests for findings in pandas_eda."""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda


# --- constant ----------------------------------------------------------------


def test_findings_names_a_column_with_a_single_distinct_non_missing_value_constant(
    constant_pd, constant_found
):
    table = pandas_eda.findings(constant_pd)

    pd.testing.assert_frame_equal(table, constant_found)


# --- near constant -----------------------------------------------------------


def test_findings_names_a_column_whose_most_frequent_value_fills_99_pct_of_rows_near_constant(
    near_constant_pd, near_constant_found
):
    table = pandas_eda.findings(near_constant_pd)

    pd.testing.assert_frame_equal(table, near_constant_found)


def test_findings_near_constant_pct_moves_the_threshold(near_constant_pd):
    table = pandas_eda.findings(near_constant_pd, near_constant_pct=98)

    near_constant = table[table["check"] == "near constant"]
    assert near_constant["column"].tolist() == ["plan", "region", "is_test"]
    assert near_constant["detail"].iloc[1] == "most frequent value 'north', in 98 of 100 rows (98.0%)"
