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


# --- date_summary ------------------------------------------------------------

# Four rows with four date columns and one that is not a date column.
# - "joined": dates with no times of day, none missing; Jan 3 twice.
# - "visited": dates with times of day, none missing.
# - "cancelled": dates with no times of day, missing in rows 1 and 3.
# - "closed": a date column with no dates at all.
# - "plan": not a date column, so it is left out.
VISITS = {
    "joined": [date(2024, 1, 1), date(2024, 1, 3), date(2024, 1, 3), date(2024, 1, 10)],
    "visited": [
        datetime(2024, 2, 1, 8, 0),
        datetime(2024, 2, 1, 20, 0),
        datetime(2024, 2, 3, 12, 0),
        datetime(2024, 2, 5, 6, 30),
    ],
    "cancelled": [date(2024, 3, 1), None, date(2024, 3, 4), None],
    "closed": [None, None, None, None],
    "plan": ["basic", "pro", "basic", "gold"],
}


def visits(library):
    """VISITS for library ("pandas" or "polars").

    pandas gets every date column as pandas datetimes, the dates with no
    times of day at midnight; polars gets joined, cancelled and closed as
    Date columns and visited as a Datetime column.
    """
    if library == "pandas":
        dates = {name: "datetime64[ns]" for name in ["joined", "visited", "cancelled", "closed"]}
        return pd.DataFrame(VISITS).astype(dates)
    return pl.DataFrame(VISITS, schema_overrides={"closed": pl.Date})


# Three times a second apart or less: midnight, then one second past twice.
# The mean is two thirds of a second past midnight, and the 25% half a
# second past it; both are rounded down to the second, to midnight.
TICKS = {"logged": [datetime(2024, 1, 1, 0, 0, 0), datetime(2024, 1, 1, 0, 0, 1), datetime(2024, 1, 1, 0, 0, 1)]}

# A frame with no date columns.
NO_DATES = {"plan": ["basic", "pro"]}

# Four orders, with two date columns that each have a time zone (see zoned_orders).
# - "paid", in UTC, has times of day and is missing in row 2: a Monday at
#   22:00, a Tuesday at 02:00, and a Thursday at 02:00.
# - "opened", in New York, is at midnight there: a Monday twice, then a
#   Friday and a Tuesday. Midnight in New York is 05:00 in UTC in January,
#   so read in UTC it would have times of day, and each order would be paid
#   less than a day after it was opened (rows 0 and 1), or before (row 3).
ZONED_ORDERS = {
    "paid": [datetime(2024, 1, 1, 22, 0), datetime(2024, 1, 2, 2, 0), None, datetime(2024, 1, 4, 2, 0)],
    "opened": [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 5), date(2024, 1, 9)],
}


def zoned_orders(library):
    """ZONED_ORDERS for library ("pandas" or "polars"), paid in UTC and opened in New York.

    pandas gets two datetime64 columns with a time zone; polars two Datetime
    columns with a time zone, opened at midnight.
    """
    if library == "pandas":
        orders = pd.DataFrame(ZONED_ORDERS).astype({"opened": "datetime64[ns]"})
        orders["paid"] = orders["paid"].dt.tz_localize("UTC")
        orders["opened"] = orders["opened"].dt.tz_localize("America/New_York")
        return orders
    return pl.DataFrame(ZONED_ORDERS, schema_overrides={"opened": pl.Datetime("us")}).with_columns(
        pl.col("paid").dt.replace_time_zone("UTC"), pl.col("opened").dt.replace_time_zone("America/New_York")
    )


DATE_SUMMARY_DTYPES = {
    "count": "int64",
    "pct_missing": "float64",
    "min": "datetime64[ns]",
    "25%": "datetime64[ns]",
    "50%": "datetime64[ns]",
    "75%": "datetime64[ns]",
    "max": "datetime64[ns]",
    "mean": "datetime64[ns]",
    "span_days": "float64",
    "n_days": "int64",
    "has_times": "bool",
}


def date_summary_table(rows: dict[str, list]) -> pd.DataFrame:
    """Build an expected date_summary table, indexed by column name, from each column's values in table order."""
    table = pd.DataFrame(
        list(rows.values()), index=pd.Index(list(rows), dtype="object"), columns=[*DATE_SUMMARY_DTYPES]
    )
    return table.astype(DATE_SUMMARY_DTYPES)


def visits_date_summary():
    """The date summary of VISITS, worked out by hand.

    Percentiles by linear interpolation: with four dates, 25% is three
    quarters of the way from the first to the second, 50% halfway from the
    second to the third, and 75% a quarter of the way from the third to the
    fourth.

    - joined: Jan 1, 3, 3 and 10. 25% is Jan 1 + 0.75 x 2 days = Jan 2 12:00;
      50% Jan 3; 75% Jan 3 + 0.25 x 7 days = Jan 4 18:00. The mean is Jan 1
      + (0 + 2 + 2 + 9) / 4 = 3.25 days = Jan 4 06:00. 9 days from first to
      last, 3 distinct days, no times of day.
    - visited: Feb 1 at 8, 20, 60 and 102.5 hours. 25% is 8 + 0.75 x 12 =
      17 h (Feb 1 17:00); 50% 20 + 0.5 x 40 = 40 h (Feb 2 16:00); 75% 60 +
      0.25 x 42.5 = 70.625 h (Feb 3 22:37:30). The mean is 190.5 / 4 =
      47.625 h (Feb 2 23:37:30). 94.5 h = 3.9375 days from first to last,
      3 distinct days (Feb 1, 3 and 5), with times of day.
    - cancelled: Mar 1 and Mar 4, 2 of 4 missing. 25% is Mar 1 + 0.25 x 3
      days = Mar 1 18:00; 50% and the mean Mar 2 12:00; 75% Mar 3 06:00.
      3 days, 2 distinct days.
    - closed: no dates, so a count of 0, 100% missing, and every statistic
      missing, but n_days, 0, and has_times, False.
    """
    t = pd.Timestamp
    return date_summary_table(
        {
            "joined": [
                4, 0.0, t("2024-01-01"), t("2024-01-02 12:00"), t("2024-01-03"), t("2024-01-04 18:00"),
                t("2024-01-10"), t("2024-01-04 06:00"), 9.0, 3, False,
            ],
            "visited": [
                4, 0.0, t("2024-02-01 08:00"), t("2024-02-01 17:00"), t("2024-02-02 16:00"),
                t("2024-02-03 22:37:30"), t("2024-02-05 06:30"), t("2024-02-02 23:37:30"), 3.9375, 3, True,
            ],
            "cancelled": [
                2, 50.0, t("2024-03-01"), t("2024-03-01 18:00"), t("2024-03-02 12:00"), t("2024-03-03 06:00"),
                t("2024-03-04"), t("2024-03-02 12:00"), 3.0, 2, False,
            ],
            "closed": [0, 100.0, None, None, None, None, None, None, None, 0, False],
        }
    )  # fmt: skip


def ticks_date_summary():
    """The date summary of TICKS: the mean (2/3 s) and the 25% (1/2 s) rounded down to midnight, 50% and 75% at 1 s."""
    t = pd.Timestamp
    midnight, second = t("2024-01-01 00:00:00"), t("2024-01-01 00:00:01")
    return date_summary_table(
        {"logged": [3, 0.0, midnight, midnight, second, second, second, midnight, 1 / 86400, 1, True]}
    )


def zoned_orders_date_summary():
    """The date summary of ZONED_ORDERS, each column read as its dates and times in its own time zone.

    - paid: Jan 1 22:00, Jan 2 02:00 and Jan 4 02:00 (0, 4 and 52 hours on),
      1 of 4 missing. 25% is halfway from the first to the second, Jan 2
      00:00; 50% Jan 2 02:00; 75% halfway from the second to the third, Jan
      3 02:00. The mean is 56 / 3 hours on = 18 h 40 min, Jan 2 16:40. 52 h
      = 2 1/6 days from first to last, 3 distinct days, with times of day.
    - opened: Jan 1, 1, 5 and 9, all at midnight in New York. 25% Jan 1; 50%
      Jan 3; 75% Jan 5 + 0.25 x 4 days = Jan 6. The mean is (0 + 0 + 4 + 8)
      / 4 = 3 days on, Jan 4. 8 days, 3 distinct days, no times of day.
    """
    t = pd.Timestamp
    return date_summary_table(
        {
            "paid": [
                3, 25.0, t("2024-01-01 22:00"), t("2024-01-02 00:00"), t("2024-01-02 02:00"),
                t("2024-01-03 02:00"), t("2024-01-04 02:00"), t("2024-01-02 16:40"), 52 / 24, 3, True,
            ],
            "opened": [
                4, 0.0, t("2024-01-01"), t("2024-01-01"), t("2024-01-03"), t("2024-01-06"), t("2024-01-09"),
                t("2024-01-04"), 8.0, 3, False,
            ],
        }
    )  # fmt: skip


def no_date_summary():
    """The empty date summary: its usual columns, no rows."""
    return date_summary_table({})


# --- calendar_counts ---------------------------------------------------------

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip

# Five visits to a shop.
# - "visited" has times of day and is missing in row 2. Its four dates are a
#   Monday, a Wednesday and a Sunday (at midnight) in 2022, and a Tuesday,
#   New Year's Eve, in 2024: nothing falls in 2023.
# - "joined" holds dates alone, all in 2023: a Wednesday twice (1 February),
#   a Saturday (4 February), a Saturday (15 July) and a Monday (17 July).
# - "renewed" is a date column with no dates at all.
# - "store" is text.
SHOP_VISITS = {
    "visited": [
        datetime(2022, 1, 3, 9, 30),  # Monday
        datetime(2022, 1, 5, 23, 59),  # Wednesday
        None,
        datetime(2022, 3, 6, 0, 0),  # Sunday
        datetime(2024, 12, 31, 18, 0),  # Tuesday
    ],
    "joined": [
        date(2023, 2, 1),  # Wednesday
        date(2023, 2, 1),
        date(2023, 2, 4),  # Saturday
        date(2023, 7, 15),  # Saturday
        date(2023, 7, 17),  # Monday
    ],
    "renewed": [None] * 5,
    "store": ["north", "south", "north", "east", "west"],
}


def shop_visits(library):
    """SHOP_VISITS for library ("pandas" or "polars").

    pandas has no date dtype, so joined and renewed are pandas datetimes at
    midnight; polars gets visited as a Datetime column, and joined and
    renewed as Date columns.
    """
    if library == "pandas":
        dtypes = {"visited": "datetime64[ns]", "joined": "datetime64[ns]", "renewed": "datetime64[ns]"}
        return pd.DataFrame(SHOP_VISITS).astype(dtypes)
    return pl.DataFrame(SHOP_VISITS, schema_overrides={"renewed": pl.Date})


def calendar_table(rows: list[tuple]) -> pd.DataFrame:
    """Build an expected calendar_counts table from its (column, part, level, n, pct) rows, with a plain index."""
    table = pd.DataFrame(rows, columns=["column", "part", "level", "n", "pct"])
    return table.astype({"column": "object", "part": "object", "level": "object", "n": "int64", "pct": "float64"})


def part_rows(column: str, part: str, levels: list[str], n: list[int], pct: list[float]) -> list[tuple]:
    """The (column, part, level, n, pct) rows of one part of one column, one per level."""
    return [(column, part, level, rows, percent) for level, rows, percent in zip(levels, n, pct)]


def visited_calendar_rows() -> list[tuple]:
    """The calendar_counts rows of SHOP_VISITS' visited: four dates, row 2 (missing) left out.

    - day of week: Monday, Tuesday, Wednesday and Sunday 1 each (25%), the rest 0
    - month: January 2 (rows 0 and 1, 50%), March 1, December 1, the rest 0
    - year: 2022 3 (75%), 2023 0, 2024 1 (25%)
    """
    return [
        *part_rows("visited", "day of week", DAYS, [1, 1, 1, 0, 0, 0, 1], [25.0, 25.0, 25.0, 0.0, 0.0, 0.0, 25.0]),
        *part_rows(
            "visited",
            "month",
            MONTHS,
            [2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [50.0, 0.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0],
        ),
        *part_rows("visited", "year", ["2022", "2023", "2024"], [3, 0, 1], [75.0, 0.0, 25.0]),
    ]


def joined_calendar_rows() -> list[tuple]:
    """The calendar_counts rows of SHOP_VISITS' joined: five dates, none missing.

    - day of week: Monday 1 (20%), Wednesday 2 (40%), Saturday 2 (40%), the rest 0
    - month: February 3 (60%), July 2 (40%), the rest 0
    - year: 2023 5 (100%)
    """
    return [
        *part_rows("joined", "day of week", DAYS, [1, 0, 2, 0, 0, 2, 0], [20.0, 0.0, 40.0, 0.0, 0.0, 40.0, 0.0]),
        *part_rows(
            "joined",
            "month",
            MONTHS,
            [0, 3, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0],
            [0.0, 60.0, 0.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        *part_rows("joined", "year", ["2023"], [5], [100.0]),
    ]


def shop_visits_calendar():
    """calendar_counts of SHOP_VISITS: visited's rows, then joined's; renewed, with no dates, has none."""
    return calendar_table(visited_calendar_rows() + joined_calendar_rows())
