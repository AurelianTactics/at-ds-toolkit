"""Tests for screen_pii in pandas_eda."""

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda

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
    MASKED_SCORE,
    MASKED_ZIP,
    MIXED_VALUES,
    NOTHING_LINES,
    NOTHING_TO_SUGGEST,
    PII_NAMES,
    PLAIN_WORDS,
    SCORES,
    WORDS_THEN_EMAILS,
    name_sentinels,
)


def text_column(values):
    """An expected masked column: text (object), with None where a value is missing."""
    return pd.Series(values, dtype="object")


def test_screen_pii_masks_values_in_order_of_first_appearance():
    screened = pandas_eda.screen_pii(pd.DataFrame(CUSTOMERS), ["email"])

    pd.testing.assert_series_equal(screened["email"], text_column(MASKED_EMAIL), check_names=False)


def test_screen_pii_masks_numbers_and_dates_to_text():
    screened = pandas_eda.screen_pii(pd.DataFrame(CUSTOMERS), ["zip", "dob"])

    pd.testing.assert_series_equal(screened["zip"], text_column(MASKED_ZIP), check_names=False)
    pd.testing.assert_series_equal(screened["dob"], text_column(MASKED_DOB), check_names=False)


def test_screen_pii_leaves_columns_not_named_as_they_are():
    df = pd.DataFrame(CUSTOMERS)

    screened = pandas_eda.screen_pii(df, ["email"])

    pd.testing.assert_frame_equal(screened.drop(columns="email"), df.drop(columns="email"))


def test_screen_pii_clear_makes_every_value_missing_and_keeps_the_column():
    screened = pandas_eda.screen_pii(pd.DataFrame(CUSTOMERS), ["email", "zip", "dob"], method="clear")

    assert list(screened.columns) == ["email", "zip", "dob", "plan"]
    assert screened[["email", "zip", "dob"]].isna().all().all()


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_screens_a_column_named_twice_as_if_named_once(method):
    df = pd.DataFrame(CUSTOMERS)

    twice = pandas_eda.screen_pii(df, ["email", "email"], method=method)
    once = pandas_eda.screen_pii(df, ["email"], method=method)

    pd.testing.assert_frame_equal(twice, once)


def test_screen_pii_raises_on_an_unknown_column():
    with pytest.raises(ValueError, match="'mail'"):
        pandas_eda.screen_pii(pd.DataFrame(CUSTOMERS), ["email", "mail"])


def test_screen_pii_raises_on_a_bad_method():
    with pytest.raises(ValueError, match="'hash'"):
        pandas_eda.screen_pii(pd.DataFrame(CUSTOMERS), ["email"], method="hash")


def test_screen_pii_does_not_modify_the_input():
    df = pd.DataFrame(CUSTOMERS)
    before = df.copy()

    pandas_eda.screen_pii(df, ["email", "zip", "dob"])
    pandas_eda.screen_pii(df, ["email", "zip", "dob"], method="clear")

    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_shares_the_columns_it_did_not_screen_with_df(method):
    df = pd.DataFrame(CUSTOMERS)

    screened = pandas_eda.screen_pii(df, ["email"], method=method)

    # "plan" is text like "email", "zip" integers, "dob" datetimes: none is copied.
    for name in ["zip", "dob", "plan"]:
        assert np.shares_memory(screened[name].to_numpy(), df[name].to_numpy()), name


def test_screen_pii_with_no_columns_returns_an_unchanged_frame():
    df = pd.DataFrame(CUSTOMERS)

    screened = pandas_eda.screen_pii(df, [])

    pd.testing.assert_frame_equal(screened, df)
    assert screened is not df


def test_screen_pii_masks_a_float_column_keeping_nan_missing():
    screened = pandas_eda.screen_pii(pd.DataFrame(SCORES), ["score"])

    pd.testing.assert_series_equal(screened["score"], text_column(MASKED_SCORE), check_names=False)


def test_screen_pii_masks_an_all_missing_column_to_all_missing():
    screened = pandas_eda.screen_pii(pd.DataFrame(ALL_MISSING), ["email"])

    pd.testing.assert_series_equal(screened["email"], text_column(MASKED_ALL_MISSING), check_names=False)


def test_screen_pii_mask_keeps_text_sentinels_as_written_and_numbers_the_other_values():
    screened = pandas_eda.screen_pii(pd.DataFrame(EMAIL_SENTINELS), ["email"])

    pd.testing.assert_series_equal(screened["email"], text_column(MASKED_EMAIL_SENTINELS), check_names=False)


def test_screen_pii_mask_keeps_text_sentinels_of_a_category_column():
    screened = pandas_eda.screen_pii(name_sentinels("pandas"), ["name"])

    pd.testing.assert_series_equal(screened["name"], text_column(MASKED_NAME_SENTINELS), check_names=False)


def test_findings_on_masked_data_reports_the_sentinels_it_kept():
    screened = pandas_eda.screen_pii(pd.DataFrame(EMAIL_SENTINELS), ["email"])

    table = pandas_eda.findings(screened)

    sentinels = table[table["check"] == "possible sentinel"].reset_index(drop=True)
    pd.testing.assert_frame_equal(sentinels, findings_table(EMAIL_SENTINELS_FOUND))


def test_screen_pii_clear_makes_text_sentinels_missing_too():
    screened = pandas_eda.screen_pii(pd.DataFrame(EMAIL_SENTINELS), ["email"], method="clear")

    assert screened["email"].isna().all()


def test_screen_pii_on_an_empty_frame_keeps_the_columns_and_no_rows():
    empty = pd.DataFrame(CUSTOMERS).head(0)

    masked = pandas_eda.screen_pii(empty, ["email", "zip", "dob"])
    cleared = pandas_eda.screen_pii(empty, ["email", "zip", "dob"], method="clear")

    for screened in (masked, cleared):
        assert list(screened.columns) == ["email", "zip", "dob", "plan"]
        assert len(screened) == 0


# --- Suggestions ---------------------------------------------------------------


def printed_lines(capsys):
    """The lines printed so far."""
    return capsys.readouterr().out.splitlines()


def test_screen_pii_suggests_a_column_whose_values_look_like_emails(capsys):
    pandas_eda.screen_pii(pd.DataFrame(CONTACTS), [])

    assert printed_lines(capsys) == CONTACTS_LINES


def test_screen_pii_with_no_columns_prints_the_suggestions_and_changes_nothing(capsys):
    df = pd.DataFrame(CONTACTS)
    before = df.copy()

    screened = pandas_eda.screen_pii(df, [])

    assert printed_lines(capsys) == CONTACTS_LINES
    pd.testing.assert_frame_equal(screened, before)


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_never_suggests_a_column_it_was_given(capsys, method):
    pandas_eda.screen_pii(pd.DataFrame(CONTACTS), ["contact"], method=method)

    assert printed_lines(capsys) == NOTHING_LINES


def test_screen_pii_gives_every_reason_for_a_column(capsys):
    pandas_eda.screen_pii(pd.DataFrame(BOTH_REASONS), [])

    assert printed_lines(capsys) == BOTH_REASONS_LINES


def test_screen_pii_checks_only_the_first_1000_values(capsys):
    pandas_eda.screen_pii(pd.DataFrame(WORDS_THEN_EMAILS), [])

    assert printed_lines(capsys) == NOTHING_LINES


@pytest.mark.parametrize(("name", "reason"), PII_NAMES)
def test_screen_pii_suggests_a_column_whose_name_looks_like_pii(capsys, name, reason):
    pandas_eda.screen_pii(pd.DataFrame({name: PLAIN_WORDS}), [])

    assert printed_lines(capsys) == [f"Not screened, may be PII: {name} ({reason})"]


def test_screen_pii_suggests_text_columns_by_their_values_only_when_more_than_half_match(capsys):
    pandas_eda.screen_pii(pd.DataFrame(LOOKALIKE_VALUES), [])

    assert printed_lines(capsys) == LOOKALIKE_VALUES_LINES


def test_screen_pii_checks_only_the_text_values_of_a_mixed_column(capsys):
    pandas_eda.screen_pii(pd.DataFrame(MIXED_VALUES), [])

    assert printed_lines(capsys) == NOTHING_LINES


def test_screen_pii_says_so_when_no_other_column_looks_like_pii(capsys):
    pandas_eda.screen_pii(pd.DataFrame(NOTHING_TO_SUGGEST), [])

    assert printed_lines(capsys) == NOTHING_LINES
