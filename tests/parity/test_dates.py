"""Parity tests for plot_counts_over_time, plot_target_rate_over_time, date_summary, calendar_counts and days_between.

The same data fed to both packages gives the same table, and
prints the same lines. The polars version counts all rows, so the demo data
is compared whole.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.dates import (
    NO_DATES,
    SIGNUP_TIMES,
    TICKS,
    UPDATE_TIMES,
    churns,
    no_signups,
    shop_visits,
    signups,
    updates,
    visits,
    zoned_orders,
)


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    ("data", "column", "options"),
    [
        pytest.param(signups, "signed_up", {}, id="signups"),  # date column, a missing date, an empty month
        pytest.param(signups, "signed_up", {"period": "week"}, id="signups by week"),
        # (other) and (missing)
        pytest.param(signups, "signed_up", {"segment": "plan", "n_segments": 1}, id="signups, segment, n_segments"),
        pytest.param(SIGNUP_TIMES, "signed_up", {"period": "day"}, id="signup_times by day"),  # times of day
        pytest.param(no_signups, "signed_up", {"segment": "plan"}, id="no_signups, segment"),  # no dates at all
    ],
)
def test_plot_counts_over_time_parity(data, column, options, capsys):
    expected = pandas_eda.plot_counts_over_time(frame(data, "pandas"), column, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.plot_counts_over_time(frame(data, "polars"), column, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# The demo notebooks' data, all rows.
@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    ("column", "options"),
    [
        pytest.param("signup_date", {"period": "day"}, id="by day"),
        pytest.param("signup_date", {"period": "week"}, id="by week"),
        pytest.param("signup_date", {}, id="no options"),
        pytest.param("signup_date", {"period": "quarter", "segment": "plan"}, id="by quarter, segment"),
        # buckets
        pytest.param(
            "signup_date", {"period": "year", "segment": "income", "n_segments": 3}, id="by year, segment, n_segments"
        ),
    ],
)
def test_plot_counts_over_time_parity_on_the_demo_data(column, options, churn_pd, churn_pl, capsys):
    expected = pandas_eda.plot_counts_over_time(churn_pd, column, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.plot_counts_over_time(churn_pl, column, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


@pytest.mark.usefixtures("shown_figures")
def test_plot_counts_over_time_parity_on_no_rows():
    expected = pandas_eda.plot_counts_over_time(frame(signups, "pandas").head(0), "signed_up", segment="plan")

    table = polars_eda.plot_counts_over_time(frame(signups, "polars").head(0), "signed_up", segment="plan")

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    ("data", "target", "column", "options"),
    [
        pytest.param(churns, "churned", "signed_up", {}, id="churns"),  # missing dates and targets, an empty month
        pytest.param(churns, "churned", "signed_up", {"period": "day"}, id="churns by day"),
        pytest.param(churns, "churned", "signed_up", {"period": "week"}, id="churns by week"),
    ],
)
def test_plot_target_rate_over_time_parity(data, target, column, options, capsys):
    expected = pandas_eda.plot_target_rate_over_time(frame(data, "pandas"), target, column, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.plot_target_rate_over_time(frame(data, "polars"), target, column, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# The demo notebooks' data, all rows.
@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    ("target", "column", "options"),
    [
        pytest.param("churned", "signup_date", {"period": "day"}, id="churned by day"),
        pytest.param("churned", "signup_date", {"period": "week"}, id="churned by week"),
        pytest.param("churned", "signup_date", {}, id="churned"),
        pytest.param("churned", "signup_date", {"period": "quarter"}, id="churned by quarter"),
        pytest.param("churned", "signup_date", {"period": "year"}, id="churned by year"),
        pytest.param("autopay", "signup_date", {}, id="autopay"),  # a True/False target
    ],
)
def test_plot_target_rate_over_time_parity_on_the_demo_data(target, column, options, churn_pd, churn_pl, capsys):
    expected = pandas_eda.plot_target_rate_over_time(churn_pd, target, column, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.plot_target_rate_over_time(churn_pl, target, column, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


@pytest.mark.usefixtures("shown_figures")
def test_plot_target_rate_over_time_parity_on_no_rows():
    expected = pandas_eda.plot_target_rate_over_time(frame(churns, "pandas").head(0), "churned", "signed_up")

    table = polars_eda.plot_target_rate_over_time(frame(churns, "polars").head(0), "churned", "signed_up")

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    ("data", "first", "second"),
    [
        # dates only: before, same, every bucket edge, a missing second date, missing first dates
        pytest.param(updates, "created", "updated", id="updates"),
        pytest.param(updates, "updated", "created", id="updates, swapped"),  # a missing first date and a later one
        pytest.param(UPDATE_TIMES, "created", "updated", id="update_times"),  # times of day
        pytest.param(zoned_orders, "opened", "paid", id="zoned_orders"),  # two different time zones
    ],
)
def test_days_between_parity(data, first, second, capsys):
    expected = pandas_eda.days_between(frame(data, "pandas"), first, second)
    expected_lines = capsys.readouterr().out

    table = polars_eda.days_between(frame(data, "polars"), first, second)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


def test_days_between_parity_on_no_first_dates(capsys):
    expected = pandas_eda.days_between(frame(updates, "pandas").iloc[[12, 13]], "created", "updated")
    expected_lines = capsys.readouterr().out

    table = polars_eda.days_between(frame(updates, "polars")[[12, 13]], "created", "updated")

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# The demo notebooks' data, all rows: signup_date and last_updated, as the demo notebooks set date_pairs.
@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param("signup_date", "last_updated", id="signup_date, last_updated"),
        pytest.param("last_updated", "signup_date", id="last_updated, signup_date"),  # mostly missing first dates
    ],
)
def test_days_between_parity_on_the_demo_data(first, second, churn_pd, churn_pl, capsys):
    expected = pandas_eda.days_between(churn_pd, first, second)
    expected_lines = capsys.readouterr().out

    table = polars_eda.days_between(churn_pl, first, second)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# --- date_summary ------------------------------------------------------------


@pytest.mark.usefixtures("every_column_printed")
@pytest.mark.parametrize(
    ("data", "options"),
    [
        # dates with and without times of day, missing dates, a column with no dates
        pytest.param(visits, {}, id="visits"),
        pytest.param(visits, {"columns": ["closed", "visited"]}, id="visits, columns"),
        pytest.param(TICKS, {}, id="ticks"),  # the mean and the 25% rounded down to the second
        pytest.param(SIGNUP_TIMES, {}, id="signup_times"),
        pytest.param(signups, {}, id="signups"),  # two Date columns, a missing date
        pytest.param(no_signups, {}, id="no_signups"),  # no dates at all
        pytest.param(NO_DATES, {}, id="no date columns"),
        pytest.param(zoned_orders, {}, id="zoned_orders"),  # time zones: UTC, and New York at midnight
    ],
)
def test_date_summary_parity(data, options, capsys):
    expected = pandas_eda.date_summary(frame(data, "pandas"), **options)
    expected_lines = capsys.readouterr().out

    summary = polars_eda.date_summary(frame(data, "polars"), **options)

    pd.testing.assert_frame_equal(summary, expected)
    assert capsys.readouterr().out == expected_lines


def test_date_summary_parity_on_no_rows(capsys):
    expected = pandas_eda.date_summary(frame(visits, "pandas").head(0))

    summary = polars_eda.date_summary(frame(visits, "polars").head(0))

    pd.testing.assert_frame_equal(summary, expected)


# The demo notebooks' data, all rows: dob a date, signup_date and last_updated with times of day.
@pytest.mark.usefixtures("every_column_printed")
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="every date column"),
        pytest.param({"columns": ["last_updated", "signup_date"]}, id="columns"),
    ],
)
def test_date_summary_parity_on_the_demo_data(options, churn_pd, churn_pl, capsys):
    expected = pandas_eda.date_summary(churn_pd, **options)
    expected_lines = capsys.readouterr().out

    summary = polars_eda.date_summary(churn_pl, **options)

    pd.testing.assert_frame_equal(summary, expected)
    assert capsys.readouterr().out == expected_lines


# --- calendar_counts ---------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "options"),
    [
        # times of day, a missing date, a year with no rows, a column with no dates, a text column
        pytest.param(shop_visits, {}, id="shop_visits"),
        pytest.param(shop_visits, {"columns": ["joined", "visited"]}, id="shop_visits, columns"),
        pytest.param(signups, {}, id="signups"),  # two date columns
        pytest.param(SIGNUP_TIMES, {}, id="signup_times"),  # times of day
        pytest.param(no_signups, {}, id="no_signups"),  # no dates at all
        pytest.param(zoned_orders, {}, id="zoned_orders"),  # time zones: days and months in each column's own
    ],
)
def test_calendar_counts_parity(data, options, capsys):
    expected = pandas_eda.calendar_counts(frame(data, "pandas"), **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.calendar_counts(frame(data, "polars"), **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines


# The demo notebooks' data, all rows.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="every date column"),
        pytest.param({"columns": ["last_updated", "signup_date"]}, id="columns"),
    ],
)
def test_calendar_counts_parity_on_the_demo_data(options, churn_pd, churn_pl, capsys):
    expected = pandas_eda.calendar_counts(churn_pd, **options)
    expected_lines = capsys.readouterr().out

    table = polars_eda.calendar_counts(churn_pl, **options)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_lines
