"""Tests for screen_pii in polars_eda."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from at_ds_toolkit.eda import polars_eda

from data.pii import (
    BOTH_REASONS_LINES,
    CONTACTS_LINES,
    LOOKALIKE_VALUES_LINES,
    MASKED_ALL_MISSING,
    MASKED_DOB,
    MASKED_EMAIL,
    MASKED_NAMES,
    MASKED_SCORE,
    MASKED_ZIP,
    NOTHING_LINES,
    PII_NAMES,
)


def text_column(values):
    """An expected masked column: text (String), with null where a value is missing."""
    return pl.Series(values, dtype=pl.String)


def test_screen_pii_returns_a_polars_dataframe(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert isinstance(screened, pl.DataFrame)


def test_screen_pii_masks_values_in_order_of_first_appearance(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert_series_equal(screened["email"], text_column(MASKED_EMAIL), check_names=False)


def test_screen_pii_masks_numbers_and_dates_to_text(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["zip", "dob"])

    assert_series_equal(screened["zip"], text_column(MASKED_ZIP), check_names=False)
    assert_series_equal(screened["dob"], text_column(MASKED_DOB), check_names=False)


def test_screen_pii_masks_a_categorical_column_to_text(names_pl):
    screened = polars_eda.screen_pii(names_pl, ["name"])

    assert_series_equal(screened["name"], text_column(MASKED_NAMES), check_names=False)


def test_screen_pii_leaves_columns_not_named_as_they_are(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert_frame_equal(screened.drop("email"), customers_pl.drop("email"))


def test_screen_pii_clear_makes_every_value_missing_and_keeps_the_column(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email", "zip", "dob"], method="clear")

    assert screened.columns == ["email", "zip", "dob", "plan"]
    assert screened.select(["email", "zip", "dob"]).null_count().row(0) == (5, 5, 5)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_screens_a_column_named_twice_as_if_named_once(customers_pl, method):
    twice = polars_eda.screen_pii(customers_pl, ["email", "email"], method=method)
    once = polars_eda.screen_pii(customers_pl, ["email"], method=method)

    assert_frame_equal(twice, once)


def test_screen_pii_raises_on_an_unknown_column(customers_pl):
    with pytest.raises(ValueError, match="'mail'"):
        polars_eda.screen_pii(customers_pl, ["email", "mail"])


def test_screen_pii_raises_on_a_bad_method(customers_pl):
    with pytest.raises(ValueError, match="'hash'"):
        polars_eda.screen_pii(customers_pl, ["email"], method="hash")


def test_screen_pii_does_not_modify_the_input(customers_pl):
    before = customers_pl.clone()

    polars_eda.screen_pii(customers_pl, ["email", "zip", "dob"])
    polars_eda.screen_pii(customers_pl, ["email", "zip", "dob"], method="clear")

    assert_frame_equal(customers_pl, before)


def test_screen_pii_with_no_columns_returns_the_data_unchanged(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, [])

    assert_frame_equal(screened, customers_pl)


def test_screen_pii_masks_a_float_column_keeping_null_and_nan_missing(scores_pl):
    screened = polars_eda.screen_pii(scores_pl, ["score"])

    assert_series_equal(screened["score"], text_column(MASKED_SCORE), check_names=False)


def test_screen_pii_masks_an_all_missing_column_to_all_missing(all_missing_pl):
    screened = polars_eda.screen_pii(all_missing_pl, ["email"])

    assert_series_equal(screened["email"], text_column(MASKED_ALL_MISSING), check_names=False)


def test_screen_pii_on_an_empty_frame_keeps_the_columns_and_no_rows(customers_pl):
    empty = customers_pl.head(0)

    masked = polars_eda.screen_pii(empty, ["email", "zip", "dob"])
    cleared = polars_eda.screen_pii(empty, ["email", "zip", "dob"], method="clear")

    for screened in (masked, cleared):
        assert screened.columns == ["email", "zip", "dob", "plan"]
        assert screened.height == 0


# --- Suggestions ---------------------------------------------------------------


def printed_lines(capsys):
    """The lines printed so far."""
    return capsys.readouterr().out.splitlines()


def test_screen_pii_suggests_a_column_whose_values_look_like_emails(capsys, contacts_pl):
    polars_eda.screen_pii(contacts_pl, [])

    assert printed_lines(capsys) == CONTACTS_LINES


def test_screen_pii_with_no_columns_prints_the_suggestions_and_changes_nothing(capsys, contacts_pl):
    before = contacts_pl.clone()

    screened = polars_eda.screen_pii(contacts_pl, [])

    assert printed_lines(capsys) == CONTACTS_LINES
    assert_frame_equal(screened, before)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_never_suggests_a_column_it_was_given(capsys, contacts_pl, method):
    polars_eda.screen_pii(contacts_pl, ["contact"], method=method)

    assert printed_lines(capsys) == NOTHING_LINES


@pytest.mark.parametrize(("name", "reason"), PII_NAMES)
def test_screen_pii_suggests_a_column_whose_name_looks_like_pii(capsys, plain_words_named_pl, name, reason):
    polars_eda.screen_pii(plain_words_named_pl(name), [])

    assert printed_lines(capsys) == [f"Not screened, may be PII: {name} ({reason})"]


def test_screen_pii_suggests_text_columns_by_their_values_only_when_more_than_half_match(capsys, lookalike_values_pl):
    polars_eda.screen_pii(lookalike_values_pl, [])

    assert printed_lines(capsys) == LOOKALIKE_VALUES_LINES


def test_screen_pii_gives_every_reason_for_a_column(capsys, both_reasons_pl):
    polars_eda.screen_pii(both_reasons_pl, [])

    assert printed_lines(capsys) == BOTH_REASONS_LINES


def test_screen_pii_checks_only_the_first_1000_values(capsys, words_then_emails_pl):
    polars_eda.screen_pii(words_then_emails_pl, [])

    assert printed_lines(capsys) == NOTHING_LINES


def test_screen_pii_says_so_when_no_other_column_looks_like_pii(capsys, nothing_to_suggest_pl):
    polars_eda.screen_pii(nothing_to_suggest_pl, [])

    assert printed_lines(capsys) == NOTHING_LINES
