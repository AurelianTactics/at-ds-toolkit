"""Hand-built data for the findings tests, one frame per check.

Each frame plants a case the check must find and a near miss it must not,
and is built so that no other check finds anything in it, unless said.
"""

from datetime import datetime

import pandas as pd
import polars as pl


def findings_table(rows):
    """Build a findings table from (column, check, detail) rows, with its dtypes and a plain 0..n index."""
    return pd.DataFrame(rows, columns=["column", "check", "detail"], dtype="object")


# The line printed, before the table, when findings is given no target.
TARGET_CHECKS_SKIPPED = "No target given, so the possible leakage and level far from baseline data checks were skipped."


# --- possible leakage --------------------------------------------------------

# Twenty rows, target "churned": 0 in the first 10 rows, 1 in the last 10.
# No level has 100 rows, so no level is far from the baseline.
# Each numeric feature holds 1 to 20 once each. Its auc is the share of the
# 100 (churned, not churned) pairs where the churned row's value is higher;
# its 20 values make 10 buckets of 2 rows, 8 of them of one class only and 2
# mixed, so its cramers_v is sqrt(8 / 10) = 0.894, just under 0.9.
# - "score": not churned 1 to 9 and 14; churned 10 to 13 and 15 to 20. 14
#   is higher than 4 churned values, so auc = 96 / 100 = 0.96: found.
# - "near_score": not churned 1 to 9 and 16, above 6 churned values:
#   auc 0.94, a near miss.
# - "risk": the mirror of score, churned 1 to 9 and 14: auc 0.04, found.
# - "near_risk": churned 1 to 9 and 16: auc 0.06, a near miss.
# - "channel": "store" in the 10 rows not churned and 1 churned row, "web"
#   in the other 9 churned rows. Two levels against two classes, so its
#   cramers_v is the phi of the 2x2 table: (10 * 9 - 0 * 1) / sqrt(11 * 9 *
#   10 * 10) = 90 / 99.499 = 0.905: found.
# Within each class the features' values come in different orders, so no
# two columns correlate at 0.9 or more.
LEAKAGE = {
    "churned": [0] * 10 + [1] * 10,
    "score": [1, 2, 3, 4, 5, 6, 7, 8, 9, 14] + [10, 11, 12, 13, 15, 16, 17, 18, 19, 20],
    "near_score": [16, 9, 8, 7, 6, 5, 4, 3, 2, 1] + [20, 19, 18, 17, 15, 14, 13, 12, 11, 10],
    "risk": [15, 10, 16, 11, 17, 12, 18, 13, 19, 20] + [5, 1, 6, 2, 7, 3, 8, 4, 9, 14],
    "near_risk": [20, 10, 19, 11, 18, 12, 17, 13, 15, 14] + [9, 16, 8, 1, 7, 2, 6, 3, 5, 4],
    "channel": ["store"] * 10 + ["store"] + ["web"] * 9,
}


def leakage_found():
    """The findings of LEAKAGE, worked by hand above."""
    return findings_table(
        [
            ("score", "possible leakage", "auc 0.96 (0.95 or more)"),
            ("risk", "possible leakage", "auc 0.04 (0.05 or less)"),
            ("channel", "possible leakage", "cramers_v 0.905 (0.9 or more)"),
        ]
    )


# --- level far from baseline -------------------------------------------------

# Four hundred rows, target "churned": 1 in the first 80 rows, 0 in the other
# 320, so the baseline is 80 / 400 = 0.2. At the default level_ratio=2 a
# level is far at a target rate of 0.4 or more, or 0.1 or less. How far a
# level is from the baseline is a ratio: its rate over the baseline, or the
# baseline over its rate, whichever is larger.
# - "region": "east" in 100 rows (45 churned, rate 0.45, far, 2.25 times the
#   baseline), "south" in 100 rows (8 churned, 0.08, far, the baseline over
#   2.5) and "north" in 200 rows (27 churned, 0.135, not far). One finding:
#   south is the farthest from the baseline (2.5 against east's 2.25, though
#   east's rate is further off: 0.25 against 0.12), and 1 more level
#   qualifies.
# - "plan": "pro" in 99 rows (45 churned, 0.455) is far by its rate but one
#   row short of min_level_rows=100: a near miss. "basic" in 301 rows (35
#   churned, 0.116) is not far.
# - "referrer": missing in 100 rows (48 churned, 0.48), so its (missing)
#   level is far; "ad" and "friend" in 150 rows each (16 churned each,
#   0.107) are not.
# Every Cramér's V is far under 0.9, so nothing is possible leakage.
FAR_LEVELS = {
    "churned": [1] * 80 + [0] * 320,
    "region": ["east"] * 45 + ["south"] * 8 + ["north"] * 27 + ["east"] * 55 + ["south"] * 92 + ["north"] * 173,
    "plan": ["pro"] * 45 + ["basic"] * 35 + ["pro"] * 54 + ["basic"] * 266,
    "referrer": [None] * 48 + ["ad"] * 16 + ["friend"] * 16 + [None] * 52 + ["ad"] * 134 + ["friend"] * 134,
}


def far_levels_found():
    """The findings of FAR_LEVELS, worked by hand above."""
    return findings_table(
        [
            (
                "region",
                "level far from baseline",
                (
                    "level 'south' has a target rate of 0.08 against a baseline of 0.2, "
                    "in 100 of 400 rows (25.0%); 1 more level qualifies"
                ),
            ),
            (
                "referrer",
                "level far from baseline",
                (
                    "level '(missing)' has a target rate of 0.48 against a baseline of 0.2, "
                    "in 100 of 400 rows (25.0%); no other level qualifies"
                ),
            ),
        ]
    )


# --- reserved label ----------------------------------------------------------

# Ten rows, target "churned": 1 in the first 5 rows, 0 in the other 5.
# - "plan": "(other)" in 2 rows and "(missing)" in 1, two of the toolkit's
#   own labels: two findings, in the order of RESERVED_LABELS. With a target,
#   plan is left out of the two data checks on the target, which would
#   raise a ValueError on it.
# - "tier": "(Other)" in 5 rows, not a reserved label: a near miss.
# - "channel": "web" in the churned rows, "store" in the others, so its
#   cramers_v is 1: possible leakage, found though plan is not checked.
RESERVED_LABEL = {
    "churned": [1] * 5 + [0] * 5,
    "plan": ["(other)", "basic", "(missing)", "pro", "basic", "(other)", "pro", "basic", "pro", "basic"],
    "tier": ["(Other)", "gold"] * 5,
    "channel": ["web"] * 5 + ["store"] * 5,
}


def reserved_label_found():
    """The findings of RESERVED_LABEL with target "churned", worked by hand above."""
    return findings_table(
        [
            ("channel", "possible leakage", "cramers_v 1.0 (0.9 or more)"),
            (
                "plan",
                "reserved label",
                (
                    "value '(other)' in 2 of 10 rows (20.0%) is one of the toolkit's own labels: "
                    "rename it, or every function that forms levels of this column raises a ValueError"
                ),
            ),
            (
                "plan",
                "reserved label",
                (
                    "value '(missing)' in 1 of 10 rows (10.0%) is one of the toolkit's own labels: "
                    "rename it, or every function that forms levels of this column raises a ValueError"
                ),
            ),
        ]
    )


# --- constant ----------------------------------------------------------------

# Ten rows.
# - "country": "US" in 8 rows, missing in 2. One distinct non-missing value,
#   so constant: 8 of 10 rows, 80.0%.
# - "currency": "USD" in 9 rows, "usd" in 1. Two distinct values: a near miss.
#   The two are similar levels, found by that check after the constant ones.
# - "version": 2 in every row. Constant: 10 of 10 rows, 100.0%.
CONSTANT = {
    "country": ["US"] * 8 + [None] * 2,
    "currency": ["USD"] * 9 + ["usd"],
    "version": [2] * 10,
}


def constant_found():
    """The findings of CONSTANT, worked by hand above."""
    return findings_table(
        [
            ("country", "constant", "only value 'US', in 8 of 10 rows (80.0%)"),
            ("version", "constant", "only value 2, in 10 of 10 rows (100.0%)"),
            ("currency", "similar levels", "1 group of similar levels; see similar_levels"),
        ]
    )


# --- near constant -----------------------------------------------------------

# A hundred rows.
# - "plan": "basic" in 99 rows, "pro" in 1. Its most frequent value fills
#   99.0% of the rows: near constant at the default near_constant_pct=99.
# - "region": "north" in 98 rows, "south" in 2: 98.0%, a near miss (found
#   with near_constant_pct=98).
# - "is_test" (boolean): False in 99 rows, True in 1: near constant.
# - "score": 1.5 in 99 rows, missing in 1. Constant, so not near constant
#   as well, though 1.5 fills 99.0% of the rows.
# The constant finding comes first, then the near constant ones, in column order.
NEAR_CONSTANT = {
    "plan": ["basic"] * 99 + ["pro"],
    "region": ["north"] * 98 + ["south"] * 2,
    "is_test": [False] * 99 + [True],
    "score": [1.5] * 99 + [None],
}


def near_constant_found():
    """The findings of NEAR_CONSTANT, worked by hand above."""
    return findings_table(
        [
            ("score", "constant", "only value 1.5, in 99 of 100 rows (99.0%)"),
            ("plan", "near constant", "most frequent value 'basic', in 99 of 100 rows (99.0%)"),
            ("is_test", "near constant", "most frequent value False, in 99 of 100 rows (99.0%)"),
        ]
    )


# --- constant and near constant dates ----------------------------------------

# A hundred rows of date columns. pandas holds a date as a datetime at
# midnight and polars as a Date; both write a date at midnight as its day.
# - "signed_up": 2024-01-01 in 99 rows, missing in 1: constant, 99 of 100
#   rows, 99.0%.
# - "renewed": 2024-02-01 in 99 rows, 2024-03-01 in 1: near constant at the
#   default near_constant_pct=99.
# - "logged_in" (dates with times): 2024-01-01 10:30 in every row: constant,
#   with its time written out.
CONSTANT_DATES = {
    "signed_up": [datetime(2024, 1, 1)] * 99 + [None],
    "renewed": [datetime(2024, 2, 1)] * 99 + [datetime(2024, 3, 1)],
    "logged_in": [datetime(2024, 1, 1, 10, 30)] * 100,
}


def constant_dates(library):
    """CONSTANT_DATES for library ("pandas" or "polars").

    pandas has no date dtype, so its columns are pandas datetimes; polars gets
    "signed_up" and "renewed" as Date columns.
    """
    if library == "pandas":
        return pd.DataFrame(CONSTANT_DATES).astype("datetime64[ns]")
    return pl.DataFrame(CONSTANT_DATES, schema_overrides={"signed_up": pl.Date, "renewed": pl.Date})


def constant_dates_found():
    """The findings of CONSTANT_DATES, worked by hand above."""
    return findings_table(
        [
            ("signed_up", "constant", "only value 2024-01-01, in 99 of 100 rows (99.0%)"),
            ("logged_in", "constant", "only value 2024-01-01 10:30:00, in 100 of 100 rows (100.0%)"),
            ("renewed", "near constant", "most frequent value 2024-02-01, in 99 of 100 rows (99.0%)"),
        ]
    )


# --- float values rounded to 3 decimals ---------------------------------------

# A hundred rows of float columns, held as float64, float32 or float16. A
# float32 or float16 holds a number near the one written, such as
# 0.12347412109375 for 0.123456 in float16, and each rounds to the same 3
# decimals.
# - "score": 0.123456 in every row: constant, written 0.123.
# - "share": 0.333333 in 99 rows, 1.666666 in 1: near constant, written 0.333.
FLOAT_VALUES = {
    "score": [0.123456] * 100,
    "share": [0.333333] * 99 + [1.666666],
}


def float32_values(library):
    """FLOAT_VALUES as float32 columns, for library ("pandas" or "polars")."""
    if library == "pandas":
        return pd.DataFrame(FLOAT_VALUES).astype("float32")
    return pl.DataFrame(FLOAT_VALUES).cast(pl.Float32)


def float16_values(library):
    """FLOAT_VALUES as float16 columns, for library ("pandas" or "polars")."""
    if library == "pandas":
        return pd.DataFrame(FLOAT_VALUES).astype("float16")
    return pl.DataFrame(FLOAT_VALUES).cast(pl.Float16)


def float_values_found():
    """The findings of FLOAT_VALUES, worked by hand above, at any float precision."""
    return findings_table(
        [
            ("score", "constant", "only value 0.123, in 100 of 100 rows (100.0%)"),
            ("share", "near constant", "most frequent value 0.333, in 99 of 100 rows (99.0%)"),
        ]
    )


# --- mostly missing ----------------------------------------------------------

# Ten rows.
# - "referrer": missing in 5 rows: 50.0%, mostly missing at the default
#   mostly_missing_pct=50.
# - "notes": missing in 4 rows: 40.0%, a near miss (found with
#   mostly_missing_pct=40).
# - "weight" (float): NaN in 6 rows, which counts as missing: 60.0%. Two
#   distinct values, so it has too few for the few distinct values check.
MOSTLY_MISSING = {
    "referrer": ["a", "b", "c", "d", "e"] + [None] * 5,
    "notes": ["u", "v", "w", "x", "y", "z"] + [None] * 4,
    "weight": [float("nan")] * 6 + [1.5, 1.5, 2.5, 2.5],
}


def mostly_missing_found():
    """The findings of MOSTLY_MISSING, worked by hand above."""
    return findings_table(
        [
            ("referrer", "mostly missing", "missing in 5 of 10 rows (50.0%)"),
            ("weight", "mostly missing", "missing in 6 of 10 rows (60.0%)"),
        ]
    )


# --- possible sentinel -------------------------------------------------------

# Twelve rows, checked against the default sentinels: -999, 9999, "", "NA",
# "null", "none", "?" and "unknown". Each numeric column has more than 10
# distinct values, so none has few distinct values.
# - "income" (int): -999 in 2 rows, its smallest value: found, 2 of 12 rows, 16.7%.
# - "balance" (int): -999 in 1 row, but -2000 is smaller and 90 is the
#   largest: a near miss.
# - "code" (float): 9999.0 in 1 row, its largest value, with a NaN: found,
#   1 of 12 rows, 8.3%.
# - "plan" (string): "Unknown " in 2 rows, "" in 1 and " None" in 1 match
#   once stripped and lowercased; "n/a" is a near miss. Most rows first, then
#   by the value as text ("" before " None").
# - "status" (a category column): "?" in 1 row.
PLANTED_SENTINELS = {
    "income": [-999, -999, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
    "balance": [-2000, -999, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90],
    "code": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 9999.0, float("nan")],
    "plan": ["basic"] * 7 + ["Unknown ", "Unknown ", " None", "", "n/a"],
    "status": ["active"] * 11 + ["?"],
}


def planted_sentinels(library):
    """PLANTED_SENTINELS for library ("pandas" or "polars").

    "status" is a category column in pandas and a Categorical column in polars.
    """
    if library == "pandas":
        return pd.DataFrame(PLANTED_SENTINELS).astype({"status": "category"})
    return pl.DataFrame(PLANTED_SENTINELS).with_columns(pl.col("status").cast(pl.Categorical))


def planted_sentinels_found():
    """The findings of PLANTED_SENTINELS, worked by hand above."""
    return findings_table(
        [
            ("income", "possible sentinel", "value -999 in 2 of 12 rows (16.7%)"),
            ("code", "possible sentinel", "value 9999.0 in 1 of 12 rows (8.3%)"),
            ("plan", "possible sentinel", "value 'Unknown ' in 2 of 12 rows (16.7%)"),
            ("plan", "possible sentinel", "value '' in 1 of 12 rows (8.3%)"),
            ("plan", "possible sentinel", "value ' None' in 1 of 12 rows (8.3%)"),
            ("status", "possible sentinel", "value '?' in 1 of 12 rows (8.3%)"),
        ]
    )


# --- nothing to find, and an all-missing column --------------------------------

# Twelve rows in which no check finds anything: every column has 12
# distinct values, none missing, and none is a sentinel. "x" is shuffled so
# that it is not a strong correlation with "id" (0.140).
NOTHING_TO_FIND = {
    "id": list(range(1, 13)),
    "name": ["Ann", "Bob", "Cy", "Di", "Ed", "Flo", "Gus", "Hal", "Ivy", "Jo", "Kai", "Lu"],
    "x": [6.5, 0.5, 9.5, 3.5, 11.5, 2.5, 7.5, 1.5, 10.5, 5.5, 4.5, 8.5],
}

# Four rows.
# - "a": missing in every row (no particular type). It has no distinct
#   value, so it is not constant: mostly missing only, 4 of 4 rows, 100.0%.
# - "b" (float): NaN in every row, the same.
# - "c": four distinct strings, nothing to find.
ALL_MISSING_COLUMN = {
    "a": [None] * 4,
    "b": [float("nan")] * 4,
    "c": ["w", "x", "y", "z"],
}


def all_missing_column_found():
    """The findings of ALL_MISSING_COLUMN, worked by hand above."""
    return findings_table(
        [
            ("a", "mostly missing", "missing in 4 of 4 rows (100.0%)"),
            ("b", "mostly missing", "missing in 4 of 4 rows (100.0%)"),
        ]
    )


# --- few distinct values -----------------------------------------------------

# Twelve rows.
# - "rating" (int): 1, 2 and 3, four times each: 3 distinct values, found.
# - "stars" (float): 0.5 to 5.0 in steps of 0.5, with 2 NaNs: 10 distinct
#   values, found at the default max_distinct=10 (not with max_distinct=9).
# - "binary" (int): 0 and 1, only 2 distinct values: a near miss.
# - "count" (int): 0 to 10, with 0 twice: 11 distinct values, a near miss.
#   Shuffled so that it is not a strong correlation with "stars" (0.121).
# - "grade" (string): 3 distinct values, but not numeric.
FEW_DISTINCT = {
    "rating": [1, 2, 3] * 4,
    "stars": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, float("nan"), float("nan")],
    "binary": [0, 1] * 6,
    "count": [3, 8, 0, 5, 10, 1, 7, 2, 9, 4, 6, 0],
    "grade": ["a", "b", "c"] * 4,
}

# The line of code in the detail is written for each package's library.
CATEGORICAL_LINES = {
    "pandas": {
        "rating": 'df["rating"] = df["rating"].astype("category")',
        "stars": 'df["stars"] = df["stars"].astype("category")',
    },
    "polars": {
        "rating": 'df = df.with_columns(pl.col("rating").cast(pl.String))',
        "stars": 'df = df.with_columns(pl.col("stars").cast(pl.String))',
    },
}


def few_distinct_found(library):
    """The findings of FEW_DISTINCT for library ("pandas" or "polars"), worked by hand above."""
    lines = CATEGORICAL_LINES[library]
    return findings_table(
        [
            (
                "rating",
                "few distinct values",
                f"3 distinct values; to treat it as a categorical column: {lines['rating']}",
            ),
            (
                "stars",
                "few distinct values",
                f"10 distinct values; to treat it as a categorical column: {lines['stars']}",
            ),
        ]
    )


# --- similar levels ----------------------------------------------------------

# Twelve rows.
# - "source": "Web Search" in 3 rows and "web search" in 2 share the form
#   "web search"; "Email" in 3 and "email" in 2 share "email"; "ads" in 2
#   shares with nothing. Two groups of similar levels: found.
# - "contact": "E-mail" ("e mail") and "email" do not share a form: a near miss.
# - "plan": "basic" in 5 rows and "Basic " in 1 share "basic"; "pro" in 6
#   does not. One group: found.
SIMILAR_LEVELS = {
    "source": ["Web Search"] * 3 + ["web search"] * 2 + ["Email"] * 3 + ["email"] * 2 + ["ads"] * 2,
    "contact": ["E-mail"] * 6 + ["email"] * 6,
    "plan": ["basic"] * 5 + ["Basic "] + ["pro"] * 6,
}


def similar_levels_found():
    """The findings of SIMILAR_LEVELS, worked by hand above."""
    return findings_table(
        [
            ("source", "similar levels", "2 groups of similar levels; see similar_levels"),
            ("plan", "similar levels", "1 group of similar levels; see similar_levels"),
        ]
    )


# 120 rows: "name" has 60 groups of two levels, "Name 1" and "name 1" to
# "Name 60" and "name 60", one row each. similar_levels shows 50 of them
# (100 rows); the finding still counts all 60.
MANY_SIMILAR_LEVELS = {"name": [f"{case} {i}" for i in range(1, 61) for case in ("Name", "name")]}
MANY_SIMILAR_LEVELS_DETAIL = "60 groups of similar levels; see similar_levels"


# --- duplicate column --------------------------------------------------------

# Twelve rows.
# - "amount" (int): 1 to 12.
# - "amount_float" (float): 1.0 to 12.0, the same values as "amount":
#   found, a copy of the earlier numeric column.
# - "city" (string): north, south, east and west, three times.
# - "city_copy" (string): the same as "city": found.
# - "region" (string): "city" with its last row missing. Its values match
#   "city" where present, but it is missing in another row: a near miss.
# - "flag" (boolean): True and False, six times each.
# - "flag_number" (int): 1 and 0 in the same rows. Python takes True for 1,
#   but a boolean is categorical and an integer numeric: a near miss.
# "amount" and "amount_float" are also a strong correlation (1.0), found by
# that check after the duplicates.
# - "signed_up" (dates): twelve days of January 2024.
# - "signed_up_copy" (dates): the same: found.
DUPLICATE_COLUMNS = {
    "amount": list(range(1, 13)),
    "amount_float": [float(value) for value in range(1, 13)],
    "city": ["north", "south", "east", "west"] * 3,
    "city_copy": ["north", "south", "east", "west"] * 3,
    "region": ["north", "south", "east", "west"] * 2 + ["north", "south", "east", None],
    "flag": [True, False] * 6,
    "flag_number": [1, 0] * 6,
    "signed_up": [datetime(2024, 1, day) for day in range(1, 13)],
    "signed_up_copy": [datetime(2024, 1, day) for day in range(1, 13)],
}


def duplicate_columns_found():
    """The findings of DUPLICATE_COLUMNS, worked by hand above."""
    return findings_table(
        [
            ("amount_float", "duplicate column", "same values and missing rows as 'amount'"),
            ("city_copy", "duplicate column", "same values and missing rows as 'city'"),
            ("signed_up_copy", "duplicate column", "same values and missing rows as 'signed_up'"),
            ("amount", "strong correlation", "correlation 1.0 with 'amount_float'"),
        ]
    )


# Twelve rows, none missing, so all three columns are missing in the same rows.
# - "signed_up" (dates): twelve days of January 2024, at midnight.
# - "signed_up_at" (datetimes): the same days at midnight: found. polars
#   holds "signed_up" as a Date column and this one as a Datetime column.
# - "logged_in_at" (datetimes): the same days, but the first at 10:30: a
#   near miss.
DUPLICATE_DATES = {
    "signed_up": [datetime(2024, 1, day) for day in range(1, 13)],
    "signed_up_at": [datetime(2024, 1, day) for day in range(1, 13)],
    "logged_in_at": [datetime(2024, 1, 1, 10, 30)] + [datetime(2024, 1, day) for day in range(2, 13)],
}


def duplicate_dates(library):
    """DUPLICATE_DATES for library ("pandas" or "polars").

    pandas has no date dtype, so its columns are pandas datetimes; polars gets
    "signed_up" as a Date column and the others as Datetime columns.
    """
    if library == "pandas":
        return pd.DataFrame(DUPLICATE_DATES).astype("datetime64[ns]")
    return pl.DataFrame(DUPLICATE_DATES, schema_overrides={"signed_up": pl.Date})


def duplicate_dates_found():
    """The findings of DUPLICATE_DATES, worked by hand above."""
    return findings_table([("signed_up_at", "duplicate column", "same values and missing rows as 'signed_up'")])


# --- strong correlation ------------------------------------------------------

# Twelve rows, each numeric column with 12 distinct values. Two patterns
# that sum to 0 and are uncorrelated with "x" and with each other:
# e = 1, -1, -1, 1 three times (its squares sum to 12) and
# f = 1, -1, -1, 1, -2, 2, 2, -2, 1, -1, -1, 1 (its squares sum to 24).
# The squares of "x" about its mean sum to 143, so for a column
# a * x + b * pattern the correlation with "x" is
# a * sqrt(143) / sqrt(a**2 * 143 + b**2 * (sum of the pattern's squares)).
# - "x": 1 to 12.
# - "up": 10 * x + 11 * e. sqrt(14300 / (14300 + 1452)) = 0.953 with "x": found.
# - "noisy": x + 1.25 * f. sqrt(143 / (143 + 37.5)) = 0.890 with "x": a near
#   miss (found with min_correlation=0.85).
# - "down": -10 * x + 11 * f. -sqrt(14300 / (14300 + 2904)) = -0.912 with
#   "x": found, as the sign does not count.
# The other pairs, from the same sums: "up" with "noisy" 1430 /
# sqrt(15752 * 180.5) = 0.848; "up" with "down" -14300 / sqrt(15752 * 17204)
# = -0.869 (found with min_correlation=0.85); "noisy" with "down" -1100 /
# sqrt(180.5 * 17204) = -0.624.
STRONG_CORRELATION = {
    "x": list(range(1, 13)),
    "up": [21, 9, 19, 51, 61, 49, 59, 91, 101, 89, 99, 131],
    "noisy": [2.25, 0.75, 1.75, 5.25, 2.5, 8.5, 9.5, 5.5, 10.25, 8.75, 9.75, 13.25],
    "down": [1, -31, -41, -29, -72, -38, -48, -102, -79, -111, -121, -109],
}


def strong_correlation_found():
    """The findings of STRONG_CORRELATION, worked by hand above."""
    return findings_table(
        [
            ("x", "strong correlation", "correlation 0.953 with 'up'"),
            ("x", "strong correlation", "correlation -0.912 with 'down'"),
        ]
    )


# --- missing together --------------------------------------------------------

# Twenty rows. For two columns missing in n_a and n_b rows, both in n_both,
# the correlation of their missing rows is
# (20 * n_both - n_a * n_b) / sqrt(n_a * (20 - n_a) * n_b * (20 - n_b)).
# - "device": missing in rows 0 to 3 (4 rows).
# - "version": missing in the same 4 rows: (80 - 16) / 64 = 1.0 with
#   "device", both missing in 4 of 20 rows (20.0%): found.
# - "screen": missing in rows 0 to 4 (5 rows): (80 - 20) / sqrt(4800) =
#   0.866 with "device" and with "version": a near miss (found with
#   min_missing_together=0.85).
# - "survey": present in rows 0 to 3 only, missing in the other 16: -1.0
#   with "device" and with "version", a strong negative: a near miss, as
#   only a positive value counts. It is mostly missing (16 of 20 rows, 80.0%).
MISSING_TOGETHER = {
    "device": [None] * 4 + ["ios", "android"] * 8,
    "version": [None] * 4 + ["v1", "v2"] * 8,
    "screen": [None] * 5 + ["small", "large", "medium"] * 5,
    "survey": ["yes", "no", "yes", "no"] + [None] * 16,
}


def missing_together_found():
    """The findings of MISSING_TOGETHER, worked by hand above."""
    return findings_table(
        [
            ("survey", "mostly missing", "missing in 16 of 20 rows (80.0%)"),
            (
                "device",
                "missing together",
                "correlation 1.0 with 'version', both missing in 4 of 20 rows (20.0%)",
            ),
        ]
    )
