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

from data import frame
from data.pii import (
    ALL_MISSING,
    BOTH_REASONS,
    CONTACTS,
    CUSTOMERS,
    EMAIL_SENTINELS,
    LOOKALIKE_VALUES,
    NOTHING_TO_SUGGEST,
    SCORES,
    WORDS_THEN_EMAILS,
    name_sentinels,
)

CHURN_PII = ["full_name", "email", "phone", "dob", "contact"]


def as_pandas_text(df: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The named columns of a polars DataFrame as pandas object (text) columns, null as None."""
    return pd.DataFrame({name: pd.Series(df[name].to_list(), dtype="object") for name in columns})


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_customers(method):
    columns = ["email", "zip", "dob"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(frame(CUSTOMERS, "polars"), columns, method=method), columns),
        pandas_eda.screen_pii(frame(CUSTOMERS, "pandas"), columns, method=method)[columns],
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_a_column_named_twice(method):
    columns = ["email", "zip", "email"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(frame(CUSTOMERS, "polars"), columns, method=method), ["email", "zip"]),
        pandas_eda.screen_pii(frame(CUSTOMERS, "pandas"), columns, method=method)[["email", "zip"]],
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_the_demo_data(churn_pd, churn_pl, method):
    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(churn_pl, CHURN_PII, method=method), CHURN_PII),
        pandas_eda.screen_pii(churn_pd, CHURN_PII, method=method)[CHURN_PII],
    )


def test_screen_pii_parity_on_a_float_column_with_nan():
    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(frame(SCORES, "polars"), ["score"]), ["score"]),
        pandas_eda.screen_pii(frame(SCORES, "pandas"), ["score"]),
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_an_all_missing_column(method):
    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(frame(ALL_MISSING, "polars"), ["email"], method=method), ["email"]),
        pandas_eda.screen_pii(frame(ALL_MISSING, "pandas"), ["email"], method=method),
    )


@pytest.mark.parametrize("method", ["mask", "clear"])
@pytest.mark.parametrize(
    ("data", "name"),
    [pytest.param(EMAIL_SENTINELS, "email", id="text"), pytest.param(name_sentinels, "name", id="category")],
)
def test_screen_pii_parity_on_a_column_with_text_sentinels(capsys, data, name, method):
    screened_pd = pandas_eda.screen_pii(frame(data, "pandas"), [name], method=method)
    pandas_lines = printed_lines(capsys)
    screened_pl = polars_eda.screen_pii(frame(data, "polars"), [name], method=method)

    pd.testing.assert_frame_equal(as_pandas_text(screened_pl, [name]), screened_pd)
    assert printed_lines(capsys) == pandas_lines


def test_findings_parity_on_masked_text_sentinels(capsys):
    table_pd = pandas_eda.findings(pandas_eda.screen_pii(frame(EMAIL_SENTINELS, "pandas"), ["email"]))
    pandas_lines = printed_lines(capsys)
    table_pl = polars_eda.findings(polars_eda.screen_pii(frame(EMAIL_SENTINELS, "polars"), ["email"]))

    pd.testing.assert_frame_equal(table_pl, table_pd)
    assert printed_lines(capsys) == pandas_lines


def printed_lines(capsys):
    """The lines printed so far."""
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(CONTACTS, id="contacts"),
        pytest.param(LOOKALIKE_VALUES, id="lookalike_values"),
        pytest.param(BOTH_REASONS, id="both_reasons"),
        pytest.param(NOTHING_TO_SUGGEST, id="nothing_to_suggest"),
        pytest.param(WORDS_THEN_EMAILS, id="words_then_emails"),
    ],
)
def test_screen_pii_parity_of_the_suggestions(capsys, data):
    pandas_eda.screen_pii(frame(data, "pandas"), [])
    pandas_lines = printed_lines(capsys)
    polars_eda.screen_pii(frame(data, "polars"), [])

    assert printed_lines(capsys) == pandas_lines


@pytest.mark.parametrize("columns", [[], ["full_name", "email", "phone", "dob"], CHURN_PII])
def test_screen_pii_parity_of_the_suggestions_on_the_demo_data(capsys, churn_pd, churn_pl, columns):
    pandas_eda.screen_pii(churn_pd, columns)
    pandas_lines = printed_lines(capsys)
    polars_eda.screen_pii(churn_pl, columns)

    assert printed_lines(capsys) == pandas_lines


@pytest.mark.parametrize("method", ["mask", "clear"])
def test_screen_pii_parity_on_an_empty_frame(method):
    columns = ["email", "zip", "dob"]

    pd.testing.assert_frame_equal(
        as_pandas_text(polars_eda.screen_pii(frame(CUSTOMERS, "polars").head(0), columns, method=method), columns),
        pandas_eda.screen_pii(frame(CUSTOMERS, "pandas").head(0), columns, method=method)[columns],
    )
