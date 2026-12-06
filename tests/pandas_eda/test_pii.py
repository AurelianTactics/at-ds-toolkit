"""Tests for screen_pii in pandas_eda."""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda
from data.pii import MASKED_DOB, MASKED_EMAIL, MASKED_ZIP


def text(values):
    """An expected masked column: text, with None where a value is missing."""
    return pd.Series(values, dtype="object")


def test_screen_pii_masks_values_in_order_of_first_appearance(customers_pd):
    screened = pandas_eda.screen_pii(customers_pd, ["email"])

    pd.testing.assert_series_equal(screened["email"], text(MASKED_EMAIL), check_names=False)


def test_screen_pii_masks_numbers_and_dates_to_text(customers_pd):
    screened = pandas_eda.screen_pii(customers_pd, ["zip", "dob"])

    pd.testing.assert_series_equal(screened["zip"], text(MASKED_ZIP), check_names=False)
    pd.testing.assert_series_equal(screened["dob"], text(MASKED_DOB), check_names=False)


def test_screen_pii_leaves_columns_not_named_as_they_are(customers_pd):
    screened = pandas_eda.screen_pii(customers_pd, ["email"])

    pd.testing.assert_frame_equal(screened.drop(columns="email"), customers_pd.drop(columns="email"))


def test_screen_pii_clear_makes_every_value_missing_and_keeps_the_column(customers_pd):
    screened = pandas_eda.screen_pii(customers_pd, ["email", "zip", "dob"], method="clear")

    assert list(screened.columns) == ["email", "zip", "dob", "plan"]
    assert screened[["email", "zip", "dob"]].isna().all().all()


def test_screen_pii_raises_on_an_unknown_column(customers_pd):
    with pytest.raises(ValueError, match="'mail'"):
        pandas_eda.screen_pii(customers_pd, ["email", "mail"])


def test_screen_pii_raises_on_a_bad_method(customers_pd):
    with pytest.raises(ValueError, match="'hash'"):
        pandas_eda.screen_pii(customers_pd, ["email"], method="hash")


def test_screen_pii_does_not_modify_the_input(customers_pd):
    before = customers_pd.copy()

    pandas_eda.screen_pii(customers_pd, ["email", "zip", "dob"])
    pandas_eda.screen_pii(customers_pd, ["email", "zip", "dob"], method="clear")

    pd.testing.assert_frame_equal(customers_pd, before)


def test_screen_pii_with_no_columns_returns_an_unchanged_copy(customers_pd):
    screened = pandas_eda.screen_pii(customers_pd, [])

    pd.testing.assert_frame_equal(screened, customers_pd)
    assert screened is not customers_pd


def test_screen_pii_masks_a_float_column_keeping_nan_missing():
    df = pd.DataFrame({"score": [1.5, float("nan"), 2.5, 1.5]})

    screened = pandas_eda.screen_pii(df, ["score"])

    expected = text(["score_1", None, "score_2", "score_1"])
    pd.testing.assert_series_equal(screened["score"], expected, check_names=False)


def test_screen_pii_masks_an_all_missing_column_to_all_missing():
    df = pd.DataFrame({"email": [None, None, None]})

    screened = pandas_eda.screen_pii(df, ["email"])

    pd.testing.assert_series_equal(screened["email"], text([None, None, None]), check_names=False)


def test_screen_pii_on_an_empty_frame_keeps_the_columns_and_no_rows(customers_pd):
    empty = customers_pd.head(0)

    masked = pandas_eda.screen_pii(empty, ["email", "zip", "dob"])
    cleared = pandas_eda.screen_pii(empty, ["email", "zip", "dob"], method="clear")

    for screened in (masked, cleared):
        assert list(screened.columns) == ["email", "zip", "dob", "plan"]
        assert len(screened) == 0
