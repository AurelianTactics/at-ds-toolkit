"""Tests for overview in pandas_eda."""

import inspect
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda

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
    WIDE,
    downcast_frame,
    empty,
    kinds_frame,
    kinds_guessed,
    kinds_table,
    models_data,
    nullable_integers,
    orders_by_customer,
    orders_by_customer_and_day,
    single_row,
    two_terabytes_pandas,
)


def non_missing_count(out, column):
    """Read a column's non-missing count from pandas' info() output."""
    match = re.search(rf"\b{column}\s+(\d+) non-null", out)
    return int(match.group(1))


def test_overview_counts_three_identical_rows_as_two_duplicates(capsys):
    pandas_eda.overview(pd.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(capsys):
    pandas_eda.overview(pd.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert "10 entries" in out
    assert "total 5 columns" in out
    assert re.search(r"\bfare\s+8 non-null\s+float64", out)
    assert non_missing_count(out, "name") == 10
    assert non_missing_count(out, "age") == 9
    assert non_missing_count(out, "survived") == 10
    assert "memory usage" in out


def test_overview_counts_all_missing_column_as_zero_non_missing(capsys):
    pandas_eda.overview(pd.DataFrame(PEOPLE))

    out = capsys.readouterr().out
    assert non_missing_count(out, "notes") == 0


def test_overview_lists_every_column_with_its_non_missing_count_whatever_the_info_limits(capsys):
    # 101 columns, more than the 100 info() lists by default; 3 rows, more
    # than a row limit of 1, under which info() leaves the counts out. The
    # limit is the same after the call.
    with pd.option_context("display.max_info_rows", 1):
        pandas_eda.overview(pd.DataFrame(WIDE))

        out = capsys.readouterr().out
        assert [non_missing_count(out, column) for column in WIDE] == [2] * 101
        assert pd.get_option("display.max_info_rows") == 1


def test_overview_returns_nothing():
    assert pandas_eda.overview(pd.DataFrame(PEOPLE)) is None


def test_overview_on_empty_dataframe(capsys):
    pandas_eda.overview(empty("pandas"))

    out = capsys.readouterr().out
    assert "0 entries" in out
    assert "total 5 columns" in out
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(capsys):
    pandas_eda.overview(single_row("pandas"))

    out = capsys.readouterr().out
    assert "1 entries" in out
    assert non_missing_count(out, "age") == 1
    assert "Duplicate rows: 0" in out


# --- duplicate_keys ---


def test_duplicate_keys_of_one_column():
    table = pandas_eda.duplicate_keys(pd.DataFrame(ORDERS), ["customer"])

    pd.testing.assert_frame_equal(table, orders_by_customer())


def test_duplicate_keys_prints_the_counts_then_displays_the_table(every_column_printed, capsys):
    pandas_eda.duplicate_keys(pd.DataFrame(ORDERS), ["customer"])

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 8 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 2"
    assert "\n".join(lines[2:]).strip() == orders_by_customer().to_string().strip()


def test_duplicate_keys_of_two_columns(capsys):
    table = pandas_eda.duplicate_keys(pd.DataFrame(ORDERS), ["customer", "day"])

    pd.testing.assert_frame_equal(table, orders_by_customer_and_day())
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"
    assert lines[1] == "Rows left out for a missing key value: 3"


def test_duplicate_keys_ties_go_to_the_key_that_sorts_first_as_text():
    table = pandas_eda.duplicate_keys(pd.DataFrame(CODES), ["code"])

    # As numbers the order would be 2, 9, 10.
    expected = pd.DataFrame({"code": [10, 2, 9], "n_rows": [2, 2, 2]})
    pd.testing.assert_frame_equal(table, expected)


def test_duplicate_keys_top_n_cuts_the_table_but_not_the_counts(capsys):
    table = pandas_eda.duplicate_keys(pd.DataFrame(CODES), ["code"], top_n=2)

    expected = pd.DataFrame({"code": [10, 2], "n_rows": [2, 2]})
    pd.testing.assert_frame_equal(table, expected)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 6 (3 duplicate keys)"


def test_duplicate_keys_prints_no_second_line_when_no_key_value_is_missing(capsys):
    pandas_eda.duplicate_keys(pd.DataFrame(CODES), ["code"])

    out = capsys.readouterr().out
    assert "missing key value" not in out


def test_duplicate_keys_with_no_duplicate_keys_is_empty_with_its_columns(capsys):
    # The first three orders are c3, c1 and c2: no key twice.
    table = pandas_eda.duplicate_keys(pd.DataFrame(ORDERS).head(3), ["customer", "day"])

    assert list(table.columns) == ["customer", "day", "n_rows"]
    assert len(table) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rows that share their key with another row: 0 (0 duplicate keys)"


def test_duplicate_keys_on_empty_dataframe():
    table = pandas_eda.duplicate_keys(empty("pandas"), ["name"])

    assert list(table.columns) == ["name", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_on_single_row():
    table = pandas_eda.duplicate_keys(single_row("pandas"), ["name", "age"])

    assert list(table.columns) == ["name", "age", "n_rows"]
    assert len(table) == 0


def test_duplicate_keys_unknown_column_raises_naming_it():
    with pytest.raises(ValueError, match="'shop'"):
        pandas_eda.duplicate_keys(pd.DataFrame(ORDERS), ["customer", "shop"])


# --- guess_column_kinds ---


def test_guess_column_kinds_gives_each_column_one_kind_and_its_reason():
    table = pandas_eda.guess_column_kinds(kinds_frame("pandas"))

    pd.testing.assert_frame_equal(table, kinds_guessed())


def test_guess_column_kinds_takes_its_thresholds_as_arguments():
    table = pandas_eda.guess_column_kinds(kinds_frame("pandas"), min_words=9, min_distinct_pct=90)

    # 8 words is now too few: "summary" is categorical. "note" is still text.
    assert table.loc["summary", "kind"] == "categorical"
    assert table.loc["note", "kind"] == "text"
    # 18 distinct values in 20 rows is now enough: "shop" and "store" are keys.
    assert table.loc["shop"].tolist() == ["key", "distinct values number 90.0% of rows"]
    assert table.loc["store"].tolist() == ["key", "distinct values number 90.0% of rows"]


def test_guess_column_kinds_text_comes_before_key():
    # The 20 distinct notes are a key once 9 words are too few for text.
    table = pandas_eda.guess_column_kinds(kinds_frame("pandas"), min_words=10)

    assert table.loc["note"].tolist() == ["key", "distinct values number 100.0% of rows"]


def test_guess_column_kinds_counts_words_between_runs_of_spaces():
    table = pandas_eda.guess_column_kinds(pd.DataFrame(SPACED), min_words=6)

    assert table.loc["note"].tolist() == ["text", "values average 6.0 words"]


def test_guess_column_kinds_integer_key_with_a_missing_value_is_numeric():
    table = pandas_eda.guess_column_kinds(pd.DataFrame(KEY_WITH_A_GAP))

    assert table.loc["order"].tolist() == ["numeric", "integer or float dtype"]


def test_guess_column_kinds_on_empty_dataframe_guesses_no_key_and_no_text():
    table = pandas_eda.guess_column_kinds(empty("pandas"))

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
    df = kinds_frame("pandas")
    before = df.copy()

    pandas_eda.guess_column_kinds(df)

    pd.testing.assert_frame_equal(df, before)


def test_guess_column_kinds_displays_the_table_with_a_column_column(every_column_printed, capsys):
    pandas_eda.guess_column_kinds(kinds_frame("pandas"))

    out = capsys.readouterr().out
    shown = kinds_guessed().rename_axis("column").reset_index()
    assert out.strip() == shown.to_string().strip()


def test_guess_column_kinds_on_the_demo_data_after_the_pii_screen(churn_pd):
    screened = pandas_eda.screen_pii(churn_pd, ["full_name", "email", "phone", "dob", "contact"])

    table = pandas_eda.guess_column_kinds(screened)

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
    result = pandas_eda.settings_from_guess(kinds_table(kinds), **settings)

    assert result == expected
    assert capsys.readouterr().out.splitlines() == expected_lines


# --- quick_models_data ---


@pytest.mark.parametrize(
    ("arguments", "kept"),
    [case[1:] for case in MODELS_DATA_CASES],
    ids=[case[0] for case in MODELS_DATA_CASES],
)
def test_quick_models_data_keeps_the_columns_the_quick_models_run_on(arguments, kept, capsys):
    result = pandas_eda.quick_models_data(models_data("pandas"), kinds_table(MODELS_DATA_KINDS), **arguments)

    pd.testing.assert_frame_equal(result, pd.DataFrame({name: MODELS_DATA[name] for name in kept}))
    assert capsys.readouterr().out == ""


def test_quick_models_data_returns_a_new_dataframe_and_leaves_df_unchanged():
    df = models_data("pandas")
    before = df.copy()

    result = pandas_eda.quick_models_data(
        df, kinds_table(MODELS_DATA_KINDS), [["customer"]], ["joined"], ["email"], drop_pii=True
    )

    assert result is not df
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("n_rows", [0, 1])
def test_quick_models_data_on_no_rows_and_on_one_row_keeps_every_row(n_rows, capsys):
    result = pandas_eda.quick_models_data(
        models_data("pandas").head(n_rows), kinds_table(MODELS_DATA_KINDS), [["customer"]], ["joined"], ["email"]
    )

    kept = ["order", "line", "renewed", "email", "price", "shop", "churned"]
    assert result.to_dict("list") == {name: MODELS_DATA[name][:n_rows] for name in kept}
    assert capsys.readouterr().out == ""


# --- downcast ---


def test_downcast_stores_an_integer_column_that_fits_as_32_bit():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df)

    assert result["fits"].dtype == "int32"
    assert result["fits"].tolist() == df["fits"].tolist()


def test_downcast_keeps_64_bits_when_a_value_does_not_fit_in_32():
    result = pandas_eda.downcast(downcast_frame("pandas"))

    assert result["too_big"].dtype == "int64"


def test_downcast_stores_a_nullable_integer_column_that_fits_as_32_bit():
    result = pandas_eda.downcast(nullable_integers("pandas"))

    assert result["fits"].dtype == "Int32"
    assert result["fits"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, pd.NA]
    assert result["too_big"].dtype == "Int64"


def test_downcast_stores_strings_as_a_category_at_half_distinct_values():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df)

    assert result["plan"].dtype == "category"
    assert result["plan"].tolist() == df["plan"].tolist()


def test_downcast_leaves_strings_alone_above_half_distinct_values():
    result = pandas_eda.downcast(downcast_frame("pandas"))

    assert result["city"].dtype == "object"


def test_downcast_counts_distinct_strings_against_the_non_missing_rows():
    result = pandas_eda.downcast(downcast_frame("pandas"))

    # 4 distinct values in 6 non-missing rows (67%), though only 40% of all 10 rows.
    assert result["colour"].dtype == "object"


def test_downcast_max_distinct_pct_moves_the_string_threshold():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df, max_distinct_pct=40)

    assert result["plan"].dtype == "object"
    assert pandas_eda.downcast(df, max_distinct_pct=60)["city"].dtype == "category"


def test_downcast_leaves_floats_booleans_dates_small_integers_and_missing_alone():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df)

    for name in ["with_gap", "price", "paid", "joined", "small", "blank"]:
        assert result[name].dtype == df[name].dtype, name


def test_downcast_holds_exactly_the_same_values():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df)

    # Cast back to the original dtypes, the copy is the original.
    pd.testing.assert_frame_equal(result.astype(df.dtypes.to_dict()), df)


def test_downcast_returns_a_new_frame_and_leaves_df_unchanged():
    df = downcast_frame("pandas")
    before = df.copy()

    result = pandas_eda.downcast(df)

    pd.testing.assert_frame_equal(df, before)
    assert result is not df


def test_downcast_shares_the_columns_it_did_not_downcast_with_df():
    df = downcast_frame("pandas")

    result = pandas_eda.downcast(df)

    # "fits" and "plan" are downcast; each column left alone keeps df's data, uncopied.
    for name in ["too_big", "with_gap", "city", "colour", "price", "paid", "joined", "small", "blank"]:
        assert np.shares_memory(result[name].to_numpy(), df[name].to_numpy()), name


def test_downcast_prints_one_line_with_the_columns_changed_and_the_memory(capsys):
    pandas_eda.downcast(downcast_frame("pandas"))

    out = capsys.readouterr().out
    assert re.fullmatch(
        r"Downcast 2 of 11 columns: 1 integer to 32-bit, 1 string to category\."
        r" Memory: \d+\.\d (bytes|KB) before, \d+\.\d (bytes|KB) after\.\n",
        out,
    )


def test_downcast_writes_a_memory_use_of_a_terabyte_or_more_in_tb(capsys):
    pandas_eda.downcast(two_terabytes_pandas())

    assert capsys.readouterr().out.endswith(" Memory: 2.0 TB before, 2.0 TB after.\n")


def test_downcast_on_empty_dataframe_changes_nothing(capsys):
    df = empty("pandas")

    result = pandas_eda.downcast(df)

    pd.testing.assert_frame_equal(result, df)
    assert capsys.readouterr().out.startswith("Downcast 0 of 5 columns: 0 integer to 32-bit, 0 string to category.")


# --- downcast changes no summary ---


def assert_same_table(after: pd.DataFrame, before: pd.DataFrame) -> None:
    """Assert that the table from the downcast data is the table from the original.

    A column of the table that holds the data's own values (such as the
    target's classes) takes its dtype from the data, so it may be 32-bit
    where it was 64-bit; it is widened back before the two are compared.
    """
    widened = after.astype({name: "int64" for name in after.columns if after[name].dtype == "int32"})
    pd.testing.assert_frame_equal(widened, before)


def test_downcast_demo_data_has_columns_of_both_sorts_to_downcast(churn_no_text_pd):
    result = pandas_eda.downcast(churn_no_text_pd)

    assert result["churned"].dtype == "int32"
    assert result["plan"].dtype == "category"


def test_every_function_that_returns_a_table_is_called_on_downcast_data():
    returns_a_table = {
        name
        for name in pandas_eda.__all__
        if inspect.signature(getattr(pandas_eda, name)).return_annotation is pd.DataFrame
        and not getattr(pandas_eda, name).__module__.endswith(".text")
    }
    called = {name for name, _, _ in TABLE_CALLS_ON_THE_DEMO_DATA}

    assert sorted(returns_a_table - called) == sorted(NOT_CALLED_ON_DOWNCAST_DATA)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    TABLE_CALLS_ON_THE_DEMO_DATA,
    ids=[f"{name}-{i}" for i, (name, _, _) in enumerate(TABLE_CALLS_ON_THE_DEMO_DATA)],
)
def test_downcast_changes_no_summary_of_the_demo_data(name, args, kwargs, churn_no_text_pd):
    function = getattr(pandas_eda, name)
    with warnings.catch_warnings(record=True) as warned_before:
        warnings.simplefilter("always")
        before = function(churn_no_text_pd, *args, **kwargs)
    downcast_df = pandas_eda.downcast(churn_no_text_pd)

    with warnings.catch_warnings(record=True) as warned_after:
        warnings.simplefilter("always")
        after = function(downcast_df, *args, **kwargs)

    assert_same_table(after, before)
    # Nor does it bring a warning (such as pandas' warnings on categories).
    new_warnings = {str(w.message) for w in warned_after} - {str(w.message) for w in warned_before}
    assert new_warnings == set()
