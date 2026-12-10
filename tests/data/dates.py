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
VISITS = {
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


def visits(library):
    """VISITS for library ("pandas" or "polars").

    pandas has no date dtype, so joined and renewed are pandas datetimes at
    midnight; polars gets visited as a Datetime column, and joined and
    renewed as Date columns.
    """
    if library == "pandas":
        dtypes = {"visited": "datetime64[ns]", "joined": "datetime64[ns]", "renewed": "datetime64[ns]"}
        return pd.DataFrame(VISITS).astype(dtypes)
    return pl.DataFrame(VISITS, schema_overrides={"renewed": pl.Date})


def calendar_table(rows: list[tuple]) -> pd.DataFrame:
    """Build an expected calendar_counts table from its (column, part, level, n, pct) rows, with a plain index."""
    table = pd.DataFrame(rows, columns=["column", "part", "level", "n", "pct"])
    return table.astype({"column": "object", "part": "object", "level": "object", "n": "int64", "pct": "float64"})


def part_rows(column: str, part: str, levels: list[str], n: list[int], pct: list[float]) -> list[tuple]:
    """The (column, part, level, n, pct) rows of one part of one column, one per level."""
    return [(column, part, level, rows, percent) for level, rows, percent in zip(levels, n, pct)]


def visited_calendar_rows() -> list[tuple]:
    """The calendar_counts rows of VISITS' visited: four dates, row 2 (missing) left out.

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
    """The calendar_counts rows of VISITS' joined: five dates, none missing.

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


def visits_calendar():
    """calendar_counts of VISITS: visited's rows, then joined's; renewed, with no dates, has none."""
    return calendar_table(visited_calendar_rows() + joined_calendar_rows())
