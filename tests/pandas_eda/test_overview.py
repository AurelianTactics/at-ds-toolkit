"""Tests for overview in pandas_eda."""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda
from data.overview import orders_by_customer, orders_by_customer_and_day


def non_missing_count(out, column):
    """Read a column's non-missing count from pandas' info() output."""
    match = re.search(rf"\b{column}\s+(\d+) non-null", out)
    return int(match.group(1))


def test_overview_counts_three_identical_rows_as_two_duplicates(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "10 entries" in out
    assert "total 5 columns" in out
    assert re.search(r"\bfare\s+8 non-null\s+float64", out)
    assert non_missing_count(out, "name") == 10
    assert non_missing_count(out, "age") == 9
    assert non_missing_count(out, "survived") == 10
    assert "memory usage" in out


def test_overview_counts_all_missing_column_as_zero_non_missing(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert non_missing_count(out, "notes") == 0


def test_overview_returns_nothing(people_pd):
    assert pandas_eda.overview(people_pd) is None


def test_overview_on_empty_dataframe(empty_pd, capsys):
    pandas_eda.overview(empty_pd)

    out = capsys.readouterr().out
    assert "0 entries" in out
    assert "total 5 columns" in out
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(single_row_pd, capsys):
    pandas_eda.overview(single_row_pd)

    out = capsys.readouterr().out
    assert "1 entries" in out
    assert non_missing_count(out, "age") == 1
    assert "Duplicate rows: 0" in out


# --- duplicate_keys ---


def test_duplicate_keys_of_one_column(orders_pd):
    table = pandas_eda.duplicate_keys(orders_pd, ["customer"])

    pd.testing.assert_frame_equal(table, orders_by_customer())


def test_duplicate_keys_prints_the_counts_then_displays_the_table(
    orders_pd, every_column_printed, capsys
):
    pandas_eda.duplicate_keys(orders_pd, ["customer"])

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 8 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 2"
    assert "\n".join(lines[2:]).strip() == orders_by_customer().to_string().strip()


def test_duplicate_keys_of_two_columns(orders_pd, capsys):
    table = pandas_eda.duplicate_keys(orders_pd, ["customer", "day"])

    pd.testing.assert_frame_equal(table, orders_by_customer_and_day())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 3"


def test_duplicate_keys_ties_go_to_the_key_that_sorts_first_as_text(codes_pd):
    table = pandas_eda.duplicate_keys(codes_pd, ["code"])

    # As numbers the order would be 2, 9, 10.
    expected = pd.DataFrame({"code": [10, 2, 9], "n_rows": [2, 2, 2]})
    pd.testing.assert_frame_equal(table, expected)


def test_duplicate_keys_top_n_cuts_the_table_but_not_the_counts(codes_pd, capsys):
    table = pandas_eda.duplicate_keys(codes_pd, ["code"], top_n=2)

    expected = pd.DataFrame({"code": [10, 2], "n_rows": [2, 2]})
    pd.testing.assert_frame_equal(table, expected)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"


def test_duplicate_keys_prints_no_second_line_when_no_key_value_is_missing(codes_pd, capsys):
    pandas_eda.duplicate_keys(codes_pd, ["code"])

    out = capsys.readouterr().out
    assert "missing key value" not in out


def test_duplicate_keys_with_no_duplicate_keys_is_empty_with_its_columns(orders_pd, capsys):
    # The first three orders are c3, c1 and c2: no key twice.
    table = pandas_eda.duplicate_keys(orders_pd.head(3), ["customer", "day"])

    assert list(table.columns) == ["customer", "day", "n_rows"]
    assert len(table) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 0 (0 duplicate keys)"


def test_duplicate_keys_on_empty_dataframe(empty_pd):
    table = pandas_eda.duplicate_keys(empty_pd, ["name"])

    assert list(table.columns) == ["name", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_on_single_row(single_row_pd):
    table = pandas_eda.duplicate_keys(single_row_pd, ["name", "age"])

    assert list(table.columns) == ["name", "age", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_unknown_column_raises_naming_it(orders_pd):
    with pytest.raises(ValueError, match="'shop'"):
        pandas_eda.duplicate_keys(orders_pd, ["customer", "shop"])
