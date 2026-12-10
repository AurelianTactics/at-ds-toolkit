"""Tests for screen_pii in polars_eda."""

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from at_ds_toolkit.eda import polars_eda

from data.findings import findings_table
from data.pii import (
    ALL_MISSING,
    BOTH_REASONS,
    BOTH_REASONS_LINES,
    CONTACTS,
    CONTACTS_LINES,
    CUSTOMERS,
    EMAIL_SENTINELS,
    EMAIL_SENTINELS_FOUND,
    LOOKALIKE_VALUES,
    LOOKALIKE_VALUES_LINES,
    MASKED_ALL_MISSING,
    MASKED_DOB,
    MASKED_EMAIL,
    MASKED_EMAIL_SENTINELS,
    MASKED_NAME_SENTINELS,
    MASKED_NAMES,
    MASKED_SCORE,
    MASKED_ZIP,
    NOTHING_LINES,
    NOTHING_TO_SUGGEST,
    PII_NAMES,
    PLAIN_WORDS,
    SCORES,
    WORDS_THEN_EMAILS,
    name_sentinels,
    names,
)


def text_column(values):
    """An expected masked column: text (String), with null where a value is missing."""
    return pl.Series(values, dtype=pl.String)


def test_screen_pii_returns_a_polars_dataframe():
    screened = polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["email"])

    assert isinstance(screened, pl.DataFrame)


def test_screen_pii_masks_values_in_order_of_first_appearance():
    screened = polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["email"])

    assert_series_equal(screened["email"], text_column(MASKED_EMAIL), check_names=False)


def test_screen_pii_masks_numbers_and_dates_to_text():
    screened = polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["zip", "dob"])

    assert_series_equal(screened["zip"], text_column(MASKED_ZIP), check_names=False)
    assert_series_equal(screened["dob"], text_column(MASKED_DOB), check_names=False)


def test_screen_pii_masks_a_categorical_column_to_text():
    screened = polars_eda.screen_pii(names("polars"), ["name"])

    assert_series_equal(screened["name"], text_column(MASKED_NAMES), check_names=False)


def test_screen_pii_leaves_columns_not_named_as_they_are():
    df = pl.DataFrame(CUSTOMERS)

    screened = polars_eda.screen_pii(df, ["email"])

    assert_frame_equal(screened.drop("email"), df.drop("email"))


def test_screen_pii_clear_makes_every_value_missing_and_keeps_the_column():
    screened = polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["email", "zip", "dob"], method="clear")

    assert screened.columns == ["email", "zip", "dob", "plan"]
    assert screened.select(["email", "zip", "dob"]).null_count().row(0) == (5, 5, 5)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_screens_a_column_named_twice_as_if_named_once(method):
    df = pl.DataFrame(CUSTOMERS)

    twice = polars_eda.screen_pii(df, ["email", "email"], method=method)
    once = polars_eda.screen_pii(df, ["email"], method=method)

    assert_frame_equal(twice, once)


def test_screen_pii_raises_on_an_unknown_column():
    with pytest.raises(ValueError, match="'mail'"):
        polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["email", "mail"])


def test_screen_pii_raises_on_a_bad_method():
    with pytest.raises(ValueError, match="'hash'"):
        polars_eda.screen_pii(pl.DataFrame(CUSTOMERS), ["email"], method="hash")


def test_screen_pii_does_not_modify_the_input():
    df = pl.DataFrame(CUSTOMERS)
    before = df.clone()

    polars_eda.screen_pii(df, ["email", "zip", "dob"])
    polars_eda.screen_pii(df, ["email", "zip", "dob"], method="clear")

    assert_frame_equal(df, before)


def test_screen_pii_with_no_columns_returns_the_data_unchanged():
    df = pl.DataFrame(CUSTOMERS)

    screened = polars_eda.screen_pii(df, [])

    assert_frame_equal(screened, df)


def test_screen_pii_masks_a_float_column_keeping_null_and_nan_missing():
    screened = polars_eda.screen_pii(pl.DataFrame(SCORES), ["score"])

    assert_series_equal(screened["score"], text_column(MASKED_SCORE), check_names=False)


def test_screen_pii_masks_an_all_missing_column_to_all_missing():
    screened = polars_eda.screen_pii(pl.DataFrame(ALL_MISSING), ["email"])

    assert_series_equal(screened["email"], text_column(MASKED_ALL_MISSING), check_names=False)


def test_screen_pii_mask_keeps_text_sentinels_as_written_and_numbers_the_other_values():
    screened = polars_eda.screen_pii(pl.DataFrame(EMAIL_SENTINELS), ["email"])

    assert_series_equal(screened["email"], text_column(MASKED_EMAIL_SENTINELS), check_names=False)


def test_screen_pii_mask_keeps_text_sentinels_of_a_categorical_column():
    screened = polars_eda.screen_pii(name_sentinels("polars"), ["name"])

    assert_series_equal(screened["name"], text_column(MASKED_NAME_SENTINELS), check_names=False)


def test_findings_on_masked_data_reports_the_sentinels_it_kept():
    screened = polars_eda.screen_pii(pl.DataFrame(EMAIL_SENTINELS), ["email"])

    table = polars_eda.findings(screened)

    sentinels = table[table["check"] == "possible sentinel"].reset_index(drop=True)
    pd.testing.assert_frame_equal(sentinels, findings_table(EMAIL_SENTINELS_FOUND))


def test_screen_pii_clear_makes_text_sentinels_missing_too():
    screened = polars_eda.screen_pii(pl.DataFrame(EMAIL_SENTINELS), ["email"], method="clear")

    assert screened["email"].null_count() == screened.height


def test_screen_pii_on_an_empty_frame_keeps_the_columns_and_no_rows():
    empty = pl.DataFrame(CUSTOMERS).head(0)

    masked = polars_eda.screen_pii(empty, ["email", "zip", "dob"])
    cleared = polars_eda.screen_pii(empty, ["email", "zip", "dob"], method="clear")

    for screened in (masked, cleared):
        assert screened.columns == ["email", "zip", "dob", "plan"]
        assert screened.height == 0


# --- Suggestions ---------------------------------------------------------------


def printed_lines(capsys):
    """The lines printed so far."""
    return capsys.readouterr().out.splitlines()


def test_screen_pii_suggests_a_column_whose_values_look_like_emails(capsys):
    polars_eda.screen_pii(pl.DataFrame(CONTACTS), [])

    assert printed_lines(capsys) == CONTACTS_LINES


def test_screen_pii_with_no_columns_prints_the_suggestions_and_changes_nothing(capsys):
    df = pl.DataFrame(CONTACTS)
    before = df.clone()

    screened = polars_eda.screen_pii(df, [])

    assert printed_lines(capsys) == CONTACTS_LINES
    assert_frame_equal(screened, before)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_never_suggests_a_column_it_was_given(capsys, method):
    polars_eda.screen_pii(pl.DataFrame(CONTACTS), ["contact"], method=method)

    assert printed_lines(capsys) == NOTHING_LINES


@pytest.mark.parametrize(("name", "reason"), PII_NAMES)
def test_screen_pii_suggests_a_column_whose_name_looks_like_pii(capsys, name, reason):
    polars_eda.screen_pii(pl.DataFrame({name: PLAIN_WORDS}), [])

    assert printed_lines(capsys) == [f"Not screened, may be PII: {name} ({reason})"]


def test_screen_pii_suggests_text_columns_by_their_values_only_when_more_than_half_match(capsys):
    polars_eda.screen_pii(pl.DataFrame(LOOKALIKE_VALUES), [])

    assert printed_lines(capsys) == LOOKALIKE_VALUES_LINES


def test_screen_pii_gives_every_reason_for_a_column(capsys):
    polars_eda.screen_pii(pl.DataFrame(BOTH_REASONS), [])

    assert printed_lines(capsys) == BOTH_REASONS_LINES


def test_screen_pii_checks_only_the_first_1000_values(capsys):
    polars_eda.screen_pii(pl.DataFrame(WORDS_THEN_EMAILS), [])

    assert printed_lines(capsys) == NOTHING_LINES


def test_screen_pii_says_so_when_no_other_column_looks_like_pii(capsys):
    polars_eda.screen_pii(pl.DataFrame(NOTHING_TO_SUGGEST), [])

    assert printed_lines(capsys) == NOTHING_LINES
