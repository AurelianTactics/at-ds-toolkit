"""Tests for overview in polars_eda."""

import re

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from at_ds_toolkit.eda import polars_eda
from data.overview import kinds_guessed, orders_by_customer, orders_by_customer_and_day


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


# --- guess_column_kinds ---


def test_guess_column_kinds_gives_each_column_one_kind_and_its_reason(kinds_pl):
    table = polars_eda.guess_column_kinds(kinds_pl)

    pd.testing.assert_frame_equal(table, kinds_guessed())


def test_guess_column_kinds_takes_its_thresholds_as_arguments(kinds_pl):
    table = polars_eda.guess_column_kinds(kinds_pl, min_words=9, min_distinct_pct=90)

    # 8 words is now too few: "summary" is categorical. "note" is still text.
    assert table.loc["summary", "kind"] == "categorical"
    assert table.loc["note", "kind"] == "text"
    # 18 distinct values in 20 rows is now enough: "shop" and "store" are keys.
    assert table.loc["shop"].tolist() == ["key", "distinct values number 90.0% of rows"]
    assert table.loc["store"].tolist() == ["key", "distinct values number 90.0% of rows"]


def test_guess_column_kinds_text_comes_before_key(kinds_pl):
    # The 20 distinct notes are a key once 9 words are too few for text.
    table = polars_eda.guess_column_kinds(kinds_pl, min_words=10)

    assert table.loc["note"].tolist() == ["key", "distinct values number 100.0% of rows"]


def test_guess_column_kinds_counts_words_between_runs_of_spaces(spaced_pl):
    table = polars_eda.guess_column_kinds(spaced_pl, min_words=6)

    assert table.loc["note"].tolist() == ["text", "values average 6.0 words"]


def test_guess_column_kinds_integer_key_with_a_missing_value_is_numeric_as_in_pandas(
    key_with_a_gap_pl,
):
    table = polars_eda.guess_column_kinds(key_with_a_gap_pl)

    assert table.loc["order"].tolist() == ["numeric", "integer or float dtype"]


def test_guess_column_kinds_string_column_of_missing_values_is_categorical():
    df = pl.DataFrame({"note": pl.Series([None] * 4, dtype=pl.String)})

    table = polars_eda.guess_column_kinds(df)

    assert table.loc["note"].tolist() == ["categorical", "no other kind fits"]


def test_guess_column_kinds_on_empty_dataframe_guesses_no_key_and_no_text(empty_pl):
    table = polars_eda.guess_column_kinds(empty_pl)

    expected = pd.DataFrame(
        {
            "kind": ["categorical", "numeric", "numeric", "categorical", "categorical"],
            "reason": ["no other kind fits", "integer or float dtype", "integer or float dtype"]
            + ["no other kind fits"] * 2,
        },
        index=["name", "age", "fare", "survived", "notes"],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_guess_column_kinds_changes_nothing_in_the_data(kinds_pl):
    before = kinds_pl.clone()

    polars_eda.guess_column_kinds(kinds_pl)

    assert_frame_equal(kinds_pl, before)


def test_guess_column_kinds_displays_the_table_with_a_column_column(
    kinds_pl, every_column_printed, capsys
):
    polars_eda.guess_column_kinds(kinds_pl)

    out = capsys.readouterr().out
    shown = kinds_guessed().rename_axis("column").reset_index()
    assert out.strip() == shown.to_string().strip()


def test_guess_column_kinds_on_the_demo_data_after_the_pii_screen(churn_pl):
    screened = polars_eda.screen_pii(churn_pl, ["full_name", "email", "phone", "dob", "contact"])

    table = polars_eda.guess_column_kinds(screened)

    assert table.loc["support_note", "kind"] == "text"
    assert table.loc["customer_id", "kind"] == "key"
    assert table.loc["signup_date", "kind"] == "date"
    assert table.loc["job_title", "kind"] == "categorical"
