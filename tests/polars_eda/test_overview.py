"""Tests for overview in polars_eda."""

import inspect
import re
import warnings

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from at_ds_toolkit.eda import polars_eda

from data.overview import (
    CODES,
    KEY_WITH_A_GAP,
    MODELS_DATA,
    MODELS_DATA_CASES,
    MODELS_DATA_KINDS,
    NOT_CALLED_ON_DOWNCAST_DATA,
    ORDERS,
    PEOPLE,
    SETTINGS_CASES,
    SPACED,
    TABLE_CALLS_ON_THE_DEMO_DATA,
    TWO_TERABYTES,
    WIDE,
    downcast_frame,
    empty,
    kinds_frame,
    kinds_guessed,
    kinds_table,
    models_data,
    orders_by_customer,
    orders_by_customer_and_day,
    single_row,
)


def column_line(out, column):
    """Read a column's dtype and non-missing count from the overview block."""
    match = re.search(rf"^{column}\s+(\S+)\s+(\d+)$", out, re.MULTILINE)
    return match.group(1), int(match.group(2))


def test_overview_counts_three_identical_rows_as_two_duplicates(capsys):
    polars_eda.overview(pl.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(capsys):
    polars_eda.overview(pl.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert "Rows: 10" in out
    assert "Columns: 5" in out
    assert column_line(out, "name") == ("String", 10)
    assert column_line(out, "age") == ("Int64", 9)
    assert column_line(out, "survived") == ("Boolean", 10)
    assert "Memory use:" in out


def test_overview_counts_null_and_nan_as_missing(capsys):
    polars_eda.overview(pl.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert column_line(out, "fare") == ("Float64", 8)


def test_overview_counts_all_missing_column_as_zero_non_missing(capsys):
    polars_eda.overview(pl.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    _, non_missing = column_line(out, "notes")
    assert non_missing == 0


def test_overview_lists_every_column_with_its_non_missing_count(capsys):
    # 101 columns, more than the 100 the pandas version's info() lists by default.
    polars_eda.overview(pl.DataFrame(WIDE))

    out = capsys.readouterr().out
    assert [column_line(out, column) for column in WIDE] == [("Int64", 2)] * 101


def test_overview_returns_nothing():
    assert polars_eda.overview(pl.DataFrame(PEOPLE)) is None


def test_overview_on_empty_dataframe(capsys):
    polars_eda.overview(empty("polars"))

    out = capsys.readouterr().out
    assert "Rows: 0" in out
    assert "Columns: 5" in out
    assert column_line(out, "fare") == ("Float64", 0)
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(capsys):
    polars_eda.overview(single_row("polars"))

    out = capsys.readouterr().out
    assert "Rows: 1" in out
    assert column_line(out, "age") == ("Int64", 1)
    assert "Duplicate rows: 0" in out


# --- duplicate_keys ---


def test_duplicate_keys_of_one_column_prints_the_counts_then_displays_the_table(every_column_printed, capsys):
    table = polars_eda.duplicate_keys(pl.DataFrame(ORDERS), ["customer"])

    pd.testing.assert_frame_equal(table, orders_by_customer())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 8 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 2"
    assert "\n".join(lines[2:]).strip() == orders_by_customer().to_string().strip()


def test_duplicate_keys_of_two_columns_shows_an_integer_column_with_missing_values_as_floats(capsys):
    table = polars_eda.duplicate_keys(pl.DataFrame(ORDERS), ["customer", "day"])

    pd.testing.assert_frame_equal(table, orders_by_customer_and_day())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 3"


def test_duplicate_keys_counts_nan_as_a_missing_key_value(capsys):
    # fare: 71.3 three times; one null and one NaN, both left out.
    table = polars_eda.duplicate_keys(pl.DataFrame(PEOPLE), ["fare"])

    pd.testing.assert_frame_equal(table, pd.DataFrame({"fare": [71.3], "n_rows": [3]}))
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "Rows left out for a missing key value: 2"


def test_duplicate_keys_ties_go_to_the_key_that_sorts_first_as_text():
    table = polars_eda.duplicate_keys(pl.DataFrame(CODES), ["code"])

    # As numbers the order would be 2, 9, 10.
    expected = pd.DataFrame({"code": [10, 2, 9], "n_rows": [2, 2, 2]})
    pd.testing.assert_frame_equal(table, expected)


def test_duplicate_keys_top_n_cuts_the_table_but_not_the_counts(capsys):
    table = polars_eda.duplicate_keys(pl.DataFrame(CODES), ["code"], top_n=2)

    expected = pd.DataFrame({"code": [10, 2], "n_rows": [2, 2]})
    pd.testing.assert_frame_equal(table, expected)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert "missing key value" not in out


def test_duplicate_keys_with_no_duplicate_keys_is_empty_with_its_columns(capsys):
    # The first three orders are c3, c1 and c2: no key twice.
    table = polars_eda.duplicate_keys(pl.DataFrame(ORDERS).head(3), ["customer", "day"])

    assert list(table.columns) == ["customer", "day", "n_rows"]
    assert len(table) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 0 (0 duplicate keys)"


def test_duplicate_keys_on_empty_dataframe():
    table = polars_eda.duplicate_keys(empty("polars"), ["name"])

    assert list(table.columns) == ["name", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_on_single_row():
    table = polars_eda.duplicate_keys(single_row("polars"), ["name", "age"])

    assert list(table.columns) == ["name", "age", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_unknown_column_raises_naming_it():
    with pytest.raises(ValueError, match="'shop'"):
        polars_eda.duplicate_keys(pl.DataFrame(ORDERS), ["customer", "shop"])


# --- guess_column_kinds ---


def test_guess_column_kinds_gives_each_column_one_kind_and_its_reason():
    table = polars_eda.guess_column_kinds(kinds_frame("polars"))

    pd.testing.assert_frame_equal(table, kinds_guessed())


def test_guess_column_kinds_takes_its_thresholds_as_arguments():
    table = polars_eda.guess_column_kinds(kinds_frame("polars"), min_words=9, min_distinct_pct=90)

    # 8 words is now too few: "summary" is categorical. "note" is still text.
    assert table.loc["summary", "kind"] == "categorical"
    assert table.loc["note", "kind"] == "text"
    # 18 distinct values in 20 rows is now enough: "shop" and "store" are keys.
    assert table.loc["shop"].tolist() == ["key", "distinct values number 90.0% of rows"]
    assert table.loc["store"].tolist() == ["key", "distinct values number 90.0% of rows"]


def test_guess_column_kinds_text_comes_before_key():
    # The 20 distinct notes are a key once 9 words are too few for text.
    table = polars_eda.guess_column_kinds(kinds_frame("polars"), min_words=10)

    assert table.loc["note"].tolist() == ["key", "distinct values number 100.0% of rows"]


def test_guess_column_kinds_counts_words_between_runs_of_spaces():
    table = polars_eda.guess_column_kinds(pl.DataFrame(SPACED), min_words=6)

    assert table.loc["note"].tolist() == ["text", "values average 6.0 words"]


def test_guess_column_kinds_integer_key_with_a_missing_value_is_numeric_as_in_pandas():
    table = polars_eda.guess_column_kinds(pl.DataFrame(KEY_WITH_A_GAP))

    assert table.loc["order"].tolist() == ["numeric", "integer or float dtype"]


def test_guess_column_kinds_string_column_of_missing_values_is_categorical():
    df = pl.DataFrame({"note": pl.Series([None] * 4, dtype=pl.String)})

    table = polars_eda.guess_column_kinds(df)

    assert table.loc["note"].tolist() == ["categorical", "no other kind fits"]


def test_guess_column_kinds_on_empty_dataframe_guesses_no_key_and_no_text():
    table = polars_eda.guess_column_kinds(empty("polars"))

    expected = pd.DataFrame(
        {
            "kind": ["categorical", "numeric", "numeric", "categorical", "categorical"],
            "reason": ["no other kind fits", "integer or float dtype", "integer or float dtype"]
            + ["no other kind fits"] * 2,
        },
        index=["name", "age", "fare", "survived", "notes"],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_guess_column_kinds_changes_nothing_in_the_data():
    df = kinds_frame("polars")
    before = df.clone()

    polars_eda.guess_column_kinds(df)

    assert_frame_equal(df, before)


def test_guess_column_kinds_displays_the_table_with_a_column_column(every_column_printed, capsys):
    polars_eda.guess_column_kinds(kinds_frame("polars"))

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


# --- settings_from_guess ---


@pytest.mark.parametrize(
    ("kinds", "settings", "expected", "expected_lines"),
    [case[1:] for case in SETTINGS_CASES],
    ids=[case[0] for case in SETTINGS_CASES],
)
def test_settings_from_guess_returns_the_settings_and_prints_one_line_each(
    kinds, settings, expected, expected_lines, capsys
):
    result = polars_eda.settings_from_guess(kinds_table(kinds), **settings)

    assert result == expected
    assert capsys.readouterr().out.splitlines() == expected_lines


# --- quick_models_data ---


@pytest.mark.parametrize(
    ("arguments", "kept"),
    [case[1:] for case in MODELS_DATA_CASES],
    ids=[case[0] for case in MODELS_DATA_CASES],
)
def test_quick_models_data_keeps_the_columns_the_quick_models_run_on(arguments, kept, capsys):
    # max_rows is over the dataset's six rows, so every row is kept, in order, and nothing is printed.
    result = polars_eda.quick_models_data(models_data("polars"), kinds_table(MODELS_DATA_KINDS), **arguments)

    pd.testing.assert_frame_equal(result, pd.DataFrame({name: MODELS_DATA[name] for name in kept}))
    assert capsys.readouterr().out == ""


def test_quick_models_data_leaves_df_unchanged():
    df = models_data("polars")
    before = df.clone()

    polars_eda.quick_models_data(
        df, kinds_table(MODELS_DATA_KINDS), [["customer"]], ["joined"], ["email"], drop_pii=True, max_rows=4
    )

    assert df.equals(before)


def test_quick_models_data_with_max_rows_under_the_rows_returns_a_pandas_sample_and_says_so(capsys):
    result = polars_eda.quick_models_data(
        models_data("polars"), kinds_table(MODELS_DATA_KINDS), [["customer"]], ["joined"], ["email"], max_rows=4
    )

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["order", "line", "renewed", "email", "price", "shop", "churned"]
    assert len(result) == 4
    # Each sampled row is a whole row of the dataset, and no row is taken twice.
    rows = pd.DataFrame(MODELS_DATA)[result.columns]
    assert result.merge(rows).shape == (4, 7)
    assert result["email"].is_unique
    assert capsys.readouterr().out.splitlines() == ["(sample of 4 of 6 rows)"]


def test_quick_models_data_takes_the_same_sample_on_every_run():
    arguments = (models_data("polars"), kinds_table(MODELS_DATA_KINDS), [["customer"]], ["joined"], ["email"])

    first = polars_eda.quick_models_data(*arguments, max_rows=3)
    second = polars_eda.quick_models_data(*arguments, max_rows=3)

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("max_rows", [1, 100_000])
@pytest.mark.parametrize("n_rows", [0, 1])
def test_quick_models_data_on_no_rows_and_on_one_row_keeps_every_row(n_rows, max_rows, capsys):
    # max_rows is at or over the rows, so no sample is taken and nothing is printed.
    result = polars_eda.quick_models_data(
        models_data("polars").head(n_rows),
        kinds_table(MODELS_DATA_KINDS),
        [["customer"]],
        ["joined"],
        ["email"],
        max_rows=max_rows,
    )

    kept = ["order", "line", "renewed", "email", "price", "shop", "churned"]
    assert isinstance(result, pd.DataFrame)
    assert result.to_dict("list") == {name: MODELS_DATA[name][:n_rows] for name in kept}
    assert capsys.readouterr().out == ""


# --- downcast ---


def test_downcast_stores_an_integer_column_that_fits_as_32_bit():
    df = downcast_frame("polars")

    result = polars_eda.downcast(df)

    assert isinstance(result, pl.DataFrame)
    assert result["fits"].dtype == pl.Int32
    assert result["fits"].to_list() == df["fits"].to_list()


def test_downcast_keeps_64_bits_when_a_value_does_not_fit_in_32():
    result = polars_eda.downcast(downcast_frame("polars"))

    assert result["too_big"].dtype == pl.Int64


def test_downcast_stores_an_integer_column_with_a_null_as_32_bit():
    result = polars_eda.downcast(downcast_frame("polars"))

    assert result["with_gap"].dtype == pl.Int32
    assert result["with_gap"].to_list() == [1, 2, 3, 4, 5, 6, 7, 8, 9, None]


def test_downcast_stores_strings_as_a_category_at_half_distinct_values():
    df = downcast_frame("polars")

    result = polars_eda.downcast(df)

    assert result["plan"].dtype == pl.Categorical
    assert result["plan"].cast(pl.String).to_list() == df["plan"].to_list()


def test_downcast_leaves_strings_alone_above_half_distinct_values():
    result = polars_eda.downcast(downcast_frame("polars"))

    assert result["city"].dtype == pl.String


def test_downcast_counts_distinct_strings_against_the_non_missing_rows():
    result = polars_eda.downcast(downcast_frame("polars"))

    # 4 distinct values in 6 non-missing rows (67%), though only 40% of all 10 rows.
    assert result["colour"].dtype == pl.String


def test_downcast_max_distinct_pct_moves_the_string_threshold():
    df = downcast_frame("polars")

    result = polars_eda.downcast(df, max_distinct_pct=40)

    assert result["plan"].dtype == pl.String
    assert polars_eda.downcast(df, max_distinct_pct=60)["city"].dtype == pl.Categorical


def test_downcast_leaves_floats_booleans_dates_small_integers_and_missing_alone():
    df = downcast_frame("polars")

    result = polars_eda.downcast(df)

    for name in ["price", "paid", "joined", "small", "blank"]:
        assert result[name].dtype == df[name].dtype, name


def test_downcast_holds_exactly_the_same_values():
    df = downcast_frame("polars")

    result = polars_eda.downcast(df)

    # Cast back to the original dtypes, the copy is the original.
    assert_frame_equal(result.cast(df.schema), df)


def test_downcast_returns_a_copy_and_leaves_df_unchanged():
    df = downcast_frame("polars")
    before = df.clone()

    result = polars_eda.downcast(df)

    assert_frame_equal(df, before)
    assert result is not df


def test_downcast_prints_one_line_with_the_columns_changed_and_the_memory(capsys):
    polars_eda.downcast(downcast_frame("polars"))

    out = capsys.readouterr().out
    assert re.fullmatch(
        r"Downcast 3 of 11 columns: 2 integer to 32-bit, 1 string to category\."
        r" Memory: \d+\.\d (bytes|KB) before, \d+\.\d (bytes|KB) after\.\n",
        out,
    )


def test_downcast_writes_a_memory_use_of_a_terabyte_or_more_in_tb(monkeypatch, capsys):
    # No test can hold 2 TB, so every polars frame reports that size.
    monkeypatch.setattr(pl.DataFrame, "estimated_size", lambda self, unit="b": TWO_TERABYTES)

    polars_eda.downcast(downcast_frame("polars"))

    assert capsys.readouterr().out.endswith(" Memory: 2.0 TB before, 2.0 TB after.\n")


def test_downcast_on_empty_dataframe_changes_only_the_integer_column(capsys):
    df = empty("polars")

    result = polars_eda.downcast(df)

    # age is Int64 with no values, so every value fits; name has no strings to count.
    assert result.schema == {**df.schema, "age": pl.Int32}
    assert result.height == 0
    assert capsys.readouterr().out.startswith("Downcast 1 of 5 columns: 1 integer to 32-bit, 0 string to category.")


# --- downcast changes no summary ---


def assert_same_table(after: pd.DataFrame, before: pd.DataFrame) -> None:
    """Assert that the table from the downcast data is the table from the original.

    A column of the table that holds the data's own values (such as the
    target's classes) takes its dtype from the data, so it may be 32-bit
    where it was 64-bit; it is widened back before the two are compared.
    """
    widened = after.astype({name: "int64" for name in after.columns if after[name].dtype == "int32"})
    pd.testing.assert_frame_equal(widened, before)


def test_downcast_demo_data_has_columns_of_both_sorts_to_downcast(churn_no_text_pl):
    result = polars_eda.downcast(churn_no_text_pl)

    assert result["churned"].dtype == pl.Int32
    assert result["plan"].dtype == pl.Categorical


def test_every_function_that_returns_a_table_is_called_on_downcast_data():
    # screen_pii and downcast return a polars DataFrame, so are named here by hand.
    returns_a_table = {
        name
        for name in polars_eda.__all__
        if inspect.signature(getattr(polars_eda, name)).return_annotation in (pd.DataFrame, pl.DataFrame)
        and not getattr(polars_eda, name).__module__.endswith(".text")
    }
    called = {name for name, _, _ in TABLE_CALLS_ON_THE_DEMO_DATA}

    assert sorted(returns_a_table - called) == sorted(NOT_CALLED_ON_DOWNCAST_DATA)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    TABLE_CALLS_ON_THE_DEMO_DATA,
    ids=[f"{name}-{i}" for i, (name, _, _) in enumerate(TABLE_CALLS_ON_THE_DEMO_DATA)],
)
def test_downcast_changes_no_summary_of_the_demo_data(name, args, kwargs, churn_no_text_pl):
    function = getattr(polars_eda, name)
    with warnings.catch_warnings(record=True) as warned_before:
        warnings.simplefilter("always")
        before = function(churn_no_text_pl, *args, **kwargs)
    downcast_df = polars_eda.downcast(churn_no_text_pl)

    with warnings.catch_warnings(record=True) as warned_after:
        warnings.simplefilter("always")
        after = function(downcast_df, *args, **kwargs)

    assert_same_table(after, before)
    # Nor does it bring a warning.
    new_warnings = {str(w.message) for w in warned_after} - {str(w.message) for w in warned_before}
    assert new_warnings == set()
