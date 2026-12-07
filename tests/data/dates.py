"""Hand-built data for the dates tests, with expected values."""

from datetime import date, datetime

import pandas as pd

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
