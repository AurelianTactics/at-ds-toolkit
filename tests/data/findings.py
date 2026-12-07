"""Hand-built data for the findings tests, one frame per check.

Each frame plants a case the check must find and a near miss it must not,
and is built so that no other check finds anything in it, unless said.
"""

from datetime import datetime

import pandas as pd


def findings_table(rows):
    """Build a findings table from (column, check, detail) rows, with its dtypes and a plain 0..n index."""
    return pd.DataFrame(rows, columns=["column", "check", "detail"], dtype="object")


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
