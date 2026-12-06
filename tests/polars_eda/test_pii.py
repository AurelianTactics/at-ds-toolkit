"""Tests for screen_pii in polars_eda."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from at_ds_toolkit.eda import polars_eda
from data.pii import MASKED_DOB, MASKED_EMAIL, MASKED_ZIP


def text(values):
    """An expected masked column: text (String), with null where a value is missing."""
    return pl.Series(values, dtype=pl.String)


def test_screen_pii_returns_a_polars_dataframe(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert isinstance(screened, pl.DataFrame)


def test_screen_pii_masks_values_in_order_of_first_appearance(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert_series_equal(screened["email"], text(MASKED_EMAIL), check_names=False)


def test_screen_pii_masks_numbers_and_dates_to_text(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["zip", "dob"])

    assert_series_equal(screened["zip"], text(MASKED_ZIP), check_names=False)
    assert_series_equal(screened["dob"], text(MASKED_DOB), check_names=False)


def test_screen_pii_masks_a_categorical_column_to_text():
    df = pl.DataFrame({"name": pl.Series(["Ann", "Bob", None, "Ann"], dtype=pl.Categorical)})

    screened = polars_eda.screen_pii(df, ["name"])

    expected = text(["name_1", "name_2", None, "name_1"])
    assert_series_equal(screened["name"], expected, check_names=False)


def test_screen_pii_leaves_columns_not_named_as_they_are(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email"])

    assert_frame_equal(screened.drop("email"), customers_pl.drop("email"))


def test_screen_pii_clear_makes_every_value_missing_and_keeps_the_column(customers_pl):
    screened = polars_eda.screen_pii(customers_pl, ["email", "zip", "dob"], method="clear")

    assert screened.columns == ["email", "zip", "dob", "plan"]
    assert screened.select(["email", "zip", "dob"]).null_count().row(0) == (5, 5, 5)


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


def test_screen_pii_masks_a_float_column_keeping_null_and_nan_missing():
    df = pl.DataFrame({"score": [1.5, float("nan"), 2.5, None, 1.5]})

    screened = polars_eda.screen_pii(df, ["score"])

    expected = text(["score_1", None, "score_2", None, "score_1"])
    assert_series_equal(screened["score"], expected, check_names=False)


def test_screen_pii_masks_an_all_missing_column_to_all_missing():
    df = pl.DataFrame({"email": [None, None, None]})

    screened = polars_eda.screen_pii(df, ["email"])

    assert_series_equal(screened["email"], text([None, None, None]), check_names=False)


def test_screen_pii_on_an_empty_frame_keeps_the_columns_and_no_rows(customers_pl):
    empty = customers_pl.head(0)

    masked = polars_eda.screen_pii(empty, ["email", "zip", "dob"])
    cleared = polars_eda.screen_pii(empty, ["email", "zip", "dob"], method="clear")

    for screened in (masked, cleared):
        assert screened.columns == ["email", "zip", "dob", "plan"]
        assert screened.height == 0
