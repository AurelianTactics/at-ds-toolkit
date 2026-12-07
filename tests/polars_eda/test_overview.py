"""Tests for overview in polars_eda."""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import polars_eda
from data.overview import orders_by_customer, orders_by_customer_and_day


def column_line(out, column):
    """Read a column's dtype and non-missing count from the overview block."""
    match = re.search(rf"^{column}\s+(\S+)\s+(\d+)$", out, re.MULTILINE)
    return match.group(1), int(match.group(2))


def test_overview_counts_three_identical_rows_as_two_duplicates(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert "Rows: 10" in out
    assert "Columns: 5" in out
    assert column_line(out, "name") == ("String", 10)
    assert column_line(out, "age") == ("Int64", 9)
    assert column_line(out, "survived") == ("Boolean", 10)
    assert "Memory use:" in out


def test_overview_counts_null_and_nan_as_missing(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    assert column_line(out, "fare") == ("Float64", 8)


def test_overview_counts_all_missing_column_as_zero_non_missing(people_pl, capsys):
    polars_eda.overview(people_pl)

    out = capsys.readouterr().out
    _, non_missing = column_line(out, "notes")
    assert non_missing == 0


def test_overview_returns_nothing(people_pl):
    assert polars_eda.overview(people_pl) is None


def test_overview_on_empty_dataframe(empty_pl, capsys):
    polars_eda.overview(empty_pl)

    out = capsys.readouterr().out
    assert "Rows: 0" in out
    assert "Columns: 5" in out
    assert column_line(out, "fare") == ("Float64", 0)
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(single_row_pl, capsys):
    polars_eda.overview(single_row_pl)

    out = capsys.readouterr().out
    assert "Rows: 1" in out
    assert column_line(out, "age") == ("Int64", 1)
    assert "Duplicate rows: 0" in out


# --- duplicate_keys ---


def test_duplicate_keys_of_one_column_prints_the_counts_then_displays_the_table(
    orders_pl, every_column_printed, capsys
):
    table = polars_eda.duplicate_keys(orders_pl, ["customer"])

    pd.testing.assert_frame_equal(table, orders_by_customer())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 8 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 2"
    assert "\n".join(lines[2:]).strip() == orders_by_customer().to_string().strip()


def test_duplicate_keys_of_two_columns_shows_an_integer_column_with_missing_values_as_floats(
    orders_pl, capsys
):
    table = polars_eda.duplicate_keys(orders_pl, ["customer", "day"])

    pd.testing.assert_frame_equal(table, orders_by_customer_and_day())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 3"


def test_duplicate_keys_counts_nan_as_a_missing_key_value(people_pl, capsys):
    # fare: 71.3 three times; one null and one NaN, both left out.
    table = polars_eda.duplicate_keys(people_pl, ["fare"])

    pd.testing.assert_frame_equal(table, pd.DataFrame({"fare": [71.3], "n_rows": [3]}))
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "Rows left out for a missing key value: 2"


def test_duplicate_keys_ties_go_to_the_key_that_sorts_first_as_text(codes_pl):
    table = polars_eda.duplicate_keys(codes_pl, ["code"])

    # As numbers the order would be 2, 9, 10.
    expected = pd.DataFrame({"code": [10, 2, 9], "n_rows": [2, 2, 2]})
    pd.testing.assert_frame_equal(table, expected)


def test_duplicate_keys_top_n_cuts_the_table_but_not_the_counts(codes_pl, capsys):
    table = polars_eda.duplicate_keys(codes_pl, ["code"], top_n=2)

    expected = pd.DataFrame({"code": [10, 2], "n_rows": [2, 2]})
    pd.testing.assert_frame_equal(table, expected)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert "missing key value" not in out


def test_duplicate_keys_with_no_duplicate_keys_is_empty_with_its_columns(orders_pl, capsys):
    # The first three orders are c3, c1 and c2: no key twice.
    table = polars_eda.duplicate_keys(orders_pl.head(3), ["customer", "day"])

    assert list(table.columns) == ["customer", "day", "n_rows"]
    assert len(table) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 0 (0 duplicate keys)"


def test_duplicate_keys_on_empty_dataframe(empty_pl):
    table = polars_eda.duplicate_keys(empty_pl, ["name"])

    assert list(table.columns) == ["name", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_on_single_row(single_row_pl):
    table = polars_eda.duplicate_keys(single_row_pl, ["name", "age"])

    assert list(table.columns) == ["name", "age", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_unknown_column_raises_naming_it(orders_pl):
    with pytest.raises(ValueError, match="'shop'"):
        polars_eda.duplicate_keys(orders_pl, ["customer", "shop"])
