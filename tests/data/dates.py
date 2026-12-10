"""Hand-built data for the dates tests, with expected values."""

from datetime import date, datetime

import pandas as pd
import polars as pl

# --- plot_counts_over_time ---------------------------------------------------

# Eight sign-ups. "signed_up" is a date column, missing in row 4. 2024-01-01
# is a Monday, so 2024-01-07 (row 2) is the Sunday that ends the first week
# and 2024-01-08 (rows 3 and 5) starts the second. Nothing falls in February.
# "renewed" is a second date column; "plan" a segment, missing in row 7.
SIGNUPS = {
    "signed_up": [
        date(2024, 1, 1),  # Monday
        date(2024, 1, 3),  # Wednesday
        date(2024, 1, 7),  # Sunday
        date(2024, 1, 8),  # Monday
        None,
        date(2024, 1, 8),
        date(2024, 3, 30),  # Saturday
        date(2024, 4, 2),  # Tuesday
    ],
    "renewed": [date(2025, 1, 1)] * 8,
    "plan": ["basic", "pro", "basic", "pro", "pro", "basic", "gold", None],
}


def signups(library):
    """SIGNUPS for library ("pandas" or "polars").

    pandas has no date dtype, so its dates are pandas datetimes at midnight;
    polars gets Date columns.
    """
    if library == "pandas":
        return pd.DataFrame(SIGNUPS).astype({"signed_up": "datetime64[ns]", "renewed": "datetime64[ns]"})
    return pl.DataFrame(SIGNUPS)


# The same sign-ups, each at a time of day. Row 2 is late on the Sunday, so
# it still falls in the first week.
SIGNUP_TIMES = {
    "signed_up": [
        datetime(2024, 1, 1, 0, 5),
        datetime(2024, 1, 3, 12, 0),
        datetime(2024, 1, 7, 23, 59),
        datetime(2024, 1, 8, 9, 30),
        None,
        datetime(2024, 1, 8, 17, 45),
        datetime(2024, 3, 30, 8, 0),
        datetime(2024, 4, 2, 13, 15),
    ],
    "plan": ["basic", "pro", "basic", "pro", "pro", "basic", "gold", None],
}

# The sign-up dates written as text, not parsed.
SIGNUP_TEXT = {"signed_up": ["2024-01-01", "2024-01-03", None]}

# A date column with no dates at all.
NO_SIGNUPS = {"signed_up": [None, None, None], "plan": ["basic", "pro", None]}


def no_signups(library):
    """NO_SIGNUPS for library ("pandas" or "polars"), with signed_up a date column of missing values."""
    if library == "pandas":
        return pd.DataFrame(NO_SIGNUPS).astype({"signed_up": "datetime64[ns]"})
    return pl.DataFrame(NO_SIGNUPS, schema_overrides={"signed_up": pl.Date})


def counts_table(period_starts: list[str], n: list[int]) -> pd.DataFrame:
    """Build an expected counts table without a segment: one column, n, indexed by period."""
    return pd.DataFrame({"n": n}, index=pd.DatetimeIndex(period_starts, name="period")).astype("int64")


def signups_by_day_first_four():
    """The first four rows of SIGNUPS by day.

    Jan 1, 3, 7 and 8 have one sign-up each; Jan 2, 4, 5 and 6 have none.
    """
    days = [f"2024-01-0{day}" for day in range(1, 9)]
    return counts_table(days, [1, 0, 1, 0, 0, 0, 1, 1])


def signups_by_week():
    """SIGNUPS by week, weeks starting on Monday, row 4 (no date) left out.

    - week of Jan 1 (Mon Jan 1 to Sun Jan 7): rows 0, 1, 2 -> 3
    - week of Jan 8: rows 3 and 5 -> 2
    - weeks of Jan 15 to Mar 18: none -> 0
    - week of Mar 25 (to Sun Mar 31): row 6, Sat Mar 30 -> 1
    - week of Apr 1: row 7, Tue Apr 2 -> 1
    """
    weeks = [
        "2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22", "2024-01-29",
        "2024-02-05", "2024-02-12", "2024-02-19", "2024-02-26",
        "2024-03-04", "2024-03-11", "2024-03-18", "2024-03-25", "2024-04-01",
    ]  # fmt: skip
    return counts_table(weeks, [3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1])


def signups_by_month():
    """SIGNUPS by month: January rows 0-3 and 5 -> 5, February none, March 1, April 1."""
    return counts_table(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"], [5, 0, 1, 1])


def signups_by_quarter():
    """SIGNUPS by quarter: Q1 (Jan to Mar) 6, Q2 (Apr) 1."""
    return counts_table(["2024-01-01", "2024-04-01"], [6, 1])


def signups_by_year():
    """SIGNUPS by year: all seven dated rows in 2024."""
    return counts_table(["2024-01-01"], [7])


def counts_by_period():
    """The counts of SIGNUPS for each period, as a dict from period to table."""
    return {
        "week": signups_by_week(),
        "month": signups_by_month(),
        "quarter": signups_by_quarter(),
        "year": signups_by_year(),
    }


def signups_by_month_and_plan():
    """SIGNUPS by month, split by plan with n_segments=1.

    The segments are formed from the seven rows with a date (row 4, a "pro"
    with no date, is left out): basic 3 (rows 0 2 5), pro 2 (rows 1 3),
    gold 1 (row 6), missing 1 (row 7). With n_segments=1 they are basic,
    then (other) for pro and gold, then (missing).

    - January (rows 0 1 2 3 5): basic 3, (other) 2, (missing) 0
    - February: none
    - March (row 6, gold): (other) 1
    - April (row 7, no plan): (missing) 1
    """
    return pd.DataFrame(
        {"basic": [3, 0, 0, 0], "(other)": [2, 0, 1, 0], "(missing)": [0, 0, 0, 1]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"], name="period"),
    ).astype("int64")


def no_rows_table():
    """The empty counts table without a segment: column n, no periods."""
    return counts_table([], [])


# --- plot_target_rate_over_time ----------------------------------------------

# Nine customers, "churned" the target. "signed_up" is missing in row 4 and
# "churned" in rows 5 and 8, so six rows are plotted: 0 1 2 3 6 7, three of
# them churned. Nothing falls in February. Over the seven rows with a known
# target (row 4 too, which has no date), four churned: the baseline is 4/7.
CHURNS = {
    "signed_up": [
        date(2024, 1, 1),  # Monday, churned
        date(2024, 1, 3),  # Wednesday
        date(2024, 1, 7),  # Sunday
        date(2024, 1, 8),  # Monday, churned
        None,  # churned, no date
        date(2024, 1, 8),  # no target
        date(2024, 3, 30),  # Saturday, churned
        date(2024, 4, 2),  # Tuesday
        date(2024, 4, 2),  # no target
    ],
    "churned": [1, 0, 0, 1, 1, None, 1, 0, None],
    "plan": ["basic", "pro", "basic", "pro", "pro", "basic", "gold", "pro", "basic"],
}


def churns(library):
    """CHURNS for library ("pandas" or "polars").

    pandas gets signed_up as pandas datetimes at midnight, and churned as
    0.0/1.0 floats with NaN; polars gets signed_up as a Date column, and
    churned as integers with nulls.
    """
    if library == "pandas":
        return pd.DataFrame(CHURNS).astype({"signed_up": "datetime64[ns]"})
    return pl.DataFrame(CHURNS)


# CHURNS' target as text, which is not a binary target.
CHURN_WORDS = {"signed_up": [date(2024, 1, 1), date(2024, 1, 3)], "churned": ["yes", "no"]}


def churn_words(library):
    """CHURN_WORDS for library ("pandas" or "polars"), with signed_up as pandas datetimes at midnight in pandas."""
    if library == "pandas":
        return pd.DataFrame(CHURN_WORDS).astype({"signed_up": "datetime64[ns]"})
    return pl.DataFrame(CHURN_WORDS)


def rates_table(period_starts: list[str], n: list[int], n_positive: list[int]) -> pd.DataFrame:
    """Build an expected target rate over time table, indexed by period.

    n and n_positive as given; target_rate is n_positive / n, missing where n is 0.
    """
    table = pd.DataFrame(
        {"n": n, "n_positive": n_positive},
        index=pd.DatetimeIndex(period_starts, name="period"),
    ).astype("int64")
    rates = [positive / rows if rows > 0 else float("nan") for positive, rows in zip(n_positive, n)]
    table["target_rate"] = pd.Series(rates, index=table.index, dtype="float64")
    return table


def churns_by_day_first_four():
    """The first four rows of CHURNS by day.

    Jan 1 (churned), 3, 7 and 8 (churned) have one row each; Jan 2, 4, 5
    and 6 have none, so their target rate is missing.
    """
    days = [f"2024-01-0{day}" for day in range(1, 9)]
    return rates_table(days, [1, 0, 1, 0, 0, 0, 1, 1], [1, 0, 0, 0, 0, 0, 0, 1])


def churns_by_week():
    """CHURNS by week, weeks starting on Monday, rows 4, 5 and 8 left out.

    - week of Jan 1 (Mon Jan 1 to Sun Jan 7): rows 0 (churned), 1, 2 -> n 3, n_positive 1
    - week of Jan 8: row 3 (churned) -> 1, 1 (row 5 has no target)
    - weeks of Jan 15 to Mar 18: none -> 0, 0, target rate missing
    - week of Mar 25: row 6 (churned), Sat Mar 30 -> 1, 1
    - week of Apr 1: row 7, Tue Apr 2 -> 1, 0 (row 8 has no target)
    """
    weeks = [
        "2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22", "2024-01-29",
        "2024-02-05", "2024-02-12", "2024-02-19", "2024-02-26",
        "2024-03-04", "2024-03-11", "2024-03-18", "2024-03-25", "2024-04-01",
    ]  # fmt: skip
    return rates_table(
        weeks,
        [3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    )


def churns_by_month():
    """CHURNS by month.

    January rows 0-3 (two churned) -> 4, 2; February none -> 0, 0, target
    rate missing; March row 6 (churned) -> 1, 1; April row 7 -> 1, 0.
    """
    return rates_table(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"], [4, 0, 1, 1], [2, 0, 1, 0])


def churns_by_quarter():
    """CHURNS by quarter: Q1 rows 0-3 and 6 (three churned) -> 5, 3; Q2 row 7 -> 1, 0."""
    return rates_table(["2024-01-01", "2024-04-01"], [5, 1], [3, 0])


def churns_by_year():
    """CHURNS by year: the six plotted rows, three churned, all in 2024."""
    return rates_table(["2024-01-01"], [6], [3])


def rates_by_period():
    """The target rates of CHURNS for each period, as a dict from period to table."""
    return {
        "week": churns_by_week(),
        "month": churns_by_month(),
        "quarter": churns_by_quarter(),
        "year": churns_by_year(),
    }


def churns_first_three_by_month():
    """The first three rows of CHURNS by month: one period, January, rows 0 (churned), 1, 2 -> 3, 1."""
    return rates_table(["2024-01-01"], [3], [1])


def no_rates_table():
    """The empty target rate over time table: n, n_positive and target_rate, no periods."""
    return rates_table([], [], [])


# --- days_between --------------------------------------------------------------

# Fourteen rows: when each was created, and when it was last updated. Dates
# only, no times of day. Row 0's update is before its creation; row 1's is
# the same day. Rows 2 to 10 are each on one edge of a bucket of whole days
# elapsed from 2024-01-01 (2024 is a leap year: 2024-03-31 is 90 days on,
# 2024-12-31 365). Row 11 was never updated; rows 12 and 13 have no created
# date and are left out, so the percents are of the 12 rows left.
UPDATES = {
    "created": [date(2024, 1, 10)] + [date(2024, 1, 1)] * 11 + [None, None],
    "updated": [
        date(2024, 1, 9),  # second before first
        date(2024, 1, 1),  # same
        date(2024, 1, 2),  # 1 day
        date(2024, 1, 8),  # 7 days
        date(2024, 1, 9),  # 8 days
        date(2024, 1, 31),  # 30 days
        date(2024, 2, 1),  # 31 days
        date(2024, 3, 31),  # 90 days
        date(2024, 4, 1),  # 91 days
        date(2024, 12, 31),  # 365 days
        date(2025, 1, 1),  # 366 days
        None,  # (missing)
        date(2024, 1, 5),  # no created date: left out
        None,  # no created date: left out
    ],
    "status": ["open"] * 14,
}


def updates(library):
    """UPDATES for library ("pandas" or "polars").

    pandas has no date dtype, so its dates are pandas datetimes at midnight;
    polars gets Date columns.
    """
    if library == "pandas":
        return pd.DataFrame(UPDATES).astype({"created": "datetime64[ns]", "updated": "datetime64[ns]"})
    return pl.DataFrame(UPDATES)


# Seven rows with times of day, every one with a created date. Elapsed time
# is rounded down to whole days, so 7 days and 23 hours is 7 days, and two
# hours across midnight is under 1 day.
UPDATE_TIMES = {
    "created": [
        datetime(2024, 1, 1, 8, 0),
        datetime(2024, 1, 1, 8, 0),
        datetime(2024, 1, 31, 23, 0),
        datetime(2024, 1, 1, 8, 0),
        datetime(2024, 1, 1, 0, 0),
        datetime(2024, 1, 1, 8, 0),
        datetime(2024, 1, 1, 8, 0),
    ],
    "updated": [
        datetime(2024, 1, 1, 8, 0),  # same, times of day included
        datetime(2024, 1, 2, 7, 59),  # 23 hours 59 minutes: under 1 day
        datetime(2024, 2, 1, 1, 0),  # 2 hours, across midnight: under 1 day
        datetime(2024, 1, 1, 7, 0),  # an hour earlier: second before first
        datetime(2024, 1, 8, 23, 0),  # 7 days 23 hours: 1 to 7 days
        datetime(2024, 1, 2, 8, 0),  # exactly 1 day: 1 to 7 days
        None,  # (missing)
    ],
}

# The levels of the days_between table, in order.
DAYS_BETWEEN_LEVELS = [
    "second before first",
    "same",
    "under 1 day",
    "1 to 7 days",
    "8 to 30 days",
    "31 to 90 days",
    "91 to 365 days",
    "over 365 days",
    "(missing)",
]


def days_between_table(n: list[int], pct: list[float]) -> pd.DataFrame:
    """Build an expected days_between table: level (every level, in order), n and pct, with a plain index."""
    table = pd.DataFrame({"level": DAYS_BETWEEN_LEVELS, "n": n, "pct": pct})
    return table.astype({"level": "object", "n": "int64", "pct": "float64"})


def updates_days_between():
    """days_between of UPDATES, created then updated: the 12 rows with a created date.

    before 1 (row 0), same 1 (row 1), under 1 day 0, 1 to 7 days 2 (rows 2
    and 3), 8 to 30 days 2 (rows 4 and 5), 31 to 90 days 2 (rows 6 and 7),
    91 to 365 days 2 (rows 8 and 9), over 365 days 1 (row 10), (missing) 1
    (row 11). A twelfth of the rows is 8.333%.
    """
    twelfth = 100 / 12
    return days_between_table(
        [1, 1, 0, 2, 2, 2, 2, 1, 1],
        [twelfth, twelfth, 0.0, 2 * twelfth, 2 * twelfth, 2 * twelfth, 2 * twelfth, twelfth, twelfth],
    )


def update_times_days_between():
    """days_between of UPDATE_TIMES, created then updated: all 7 rows.

    before 1 (row 3), same 1 (row 0), under 1 day 2 (rows 1 and 2), 1 to 7
    days 2 (rows 4 and 5), (missing) 1 (row 6), none in the longer buckets.
    """
    seventh = 100 / 7
    return days_between_table(
        [1, 1, 2, 2, 0, 0, 0, 0, 1],
        [seventh, seventh, 2 * seventh, 2 * seventh, 0.0, 0.0, 0.0, 0.0, seventh],
    )


def no_dates_days_between():
    """The days_between table with no row to compare: every level, n 0, pct missing."""
    return days_between_table([0] * 9, [float("nan")] * 9)
