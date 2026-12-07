"""Parity tests for screen_pii.

The same data fed to both packages prints the same suggestions, and gives
the same screened columns once the polars result is converted to pandas. Screened columns are always text or
missing, so each is converted to a pandas object column, null becoming None
(polars' own to_pandas needs pyarrow, which the toolkit does not install).
"""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda
from data.pii import BOTH_REASONS, CONTACTS, LOOKALIKE_VALUES, NOTHING_TO_SUGGEST, WORDS_THEN_EMAILS

CHURN_PII = ["full_name", "email", "phone", "dob", "contact"]


def as_pandas_text(df: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The named columns of a polars DataFrame as pandas object (text) columns, null as None."""
    return pd.DataFrame({name: pd.Series(df[name].to_list(), dtype="object") for name in columns})


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_customers(customers_pd, customers_pl, method):
    columns = ["email", "zip", "dob"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(customers_pl, columns, method=method), columns),
        pandas_eda.screen_pii(customers_pd, columns, method=method)[columns],
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_a_column_named_twice(customers_pd, customers_pl, method):
    columns = ["email", "zip", "email"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(customers_pl, columns, method=method), ["email", "zip"]),
        pandas_eda.screen_pii(customers_pd, columns, method=method)[["email", "zip"]],
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_the_demo_data(churn_pd, churn_pl, method):
    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(churn_pl, CHURN_PII, method=method), CHURN_PII),
        pandas_eda.screen_pii(churn_pd, CHURN_PII, method=method)[CHURN_PII],
    )


def test_screen_pii_parity_on_a_float_column_with_nan():
    data = {"score": [1.5, float("nan"), 2.5, None, 1.5]}

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(pl.DataFrame(data), ["score"]), ["score"]),
        pandas_eda.screen_pii(pd.DataFrame(data), ["score"]),
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_an_all_missing_column(method):
    data = {"email": [None, None, None]}

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(pl.DataFrame(data), ["email"], method=method), ["email"]),
        pandas_eda.screen_pii(pd.DataFrame(data), ["email"], method=method),
    )


def printed_lines(capsys):
    """The lines printed so far."""
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("data", [CONTACTS, LOOKALIKE_VALUES, BOTH_REASONS, NOTHING_TO_SUGGEST, WORDS_THEN_EMAILS])
def test_screen_pii_parity_of_the_suggestions(capsys, data):
    pandas_eda.screen_pii(pd.DataFrame(data), [])
    pandas_lines = printed_lines(capsys)
    polars_eda.screen_pii(pl.DataFrame(data), [])

    assert printed_lines(capsys) == pandas_lines


@pytest.mark.parametrize("columns", [[], ["full_name", "email", "phone", "dob"], CHURN_PII])
def test_screen_pii_parity_of_the_suggestions_on_the_demo_data(capsys, churn_pd, churn_pl, columns):
    pandas_eda.screen_pii(churn_pd, columns)
    pandas_lines = printed_lines(capsys)
    polars_eda.screen_pii(churn_pl, columns)

    assert printed_lines(capsys) == pandas_lines


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_an_empty_frame(customers_pd, customers_pl, method):
    columns = ["email", "zip", "dob"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(customers_pl.head(0), columns, method=method), columns),
        pandas_eda.screen_pii(customers_pd.head(0), columns, method=method)[columns],
    )
