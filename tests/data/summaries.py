"""Hand-built data for the categorical and numeric summary tests, with expected values."""

import math
from datetime import datetime

import pandas as pd
import polars as pl

NAN = float("nan")

# --- categorical_summary -----------------------------------------------------

# Ten passengers for the categorical summary, one column per case to check.
# - "sex": 5 female and 5 male, a tie, so top is "female" (sorts first), 50%.
# - "alone": boolean, 6 True and 4 False, so top is True, 60%.
# - "deck": 3 missing; B 4, C 2, E 1, so 3 distinct and top "B", 40% of all rows.
# - "ticket": every value unique, so 10 distinct and top "A1" (sorts first), 10%.
# - "country": a single distinct value, so 1 distinct and top "UK", 100%.
# - "cabin": missing in every row, so 0 distinct and no top.
# - "klass": a category column; Third 5, First 3, Second 2, so top "Third", 50%.
# - "age", "fare" (numeric) and "boarded" (datetime) are not categorical.
PASSENGERS = {
    "sex": ["male", "female", "female", "male", "female", "male", "male", "female", "male", "female"],
    "alone": [True, False, True, True, False, True, False, True, True, False],
    "deck": ["B", None, "C", "B", None, "B", "E", None, "C", "B"],
    "ticket": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10"],
    "country": ["UK"] * 10,
    "cabin": [None] * 10,
    "klass": ["Third", "First", "Third", "Second", "Third", "First", "Second", "Third", "Third", "First"],
    "age": [22, 38, 26, 35, 35, 54, 2, 27, 14, 4],
    "fare": [7.25, 71.28, 7.92, 53.1, 8.05, 51.86, 21.07, 11.13, 30.07, 16.7],
    "boarded": [datetime(1912, 4, 10)] * 10,
}


def passengers(library):
    """PASSENGERS for library ("pandas" or "polars"), with "klass" a category column."""
    if library == "pandas":
        df = pd.DataFrame(PASSENGERS)
        df["klass"] = df["klass"].astype("category")
        return df
    return pl.DataFrame(PASSENGERS).with_columns(pl.col("klass").cast(pl.Categorical))


def first_three_passengers_display():
    """The categorical summary of the first three rows of PASSENGERS, as displayed.

    The column names move from the index into a ``column`` column, and
    top_pct is rounded to 3 decimals: 2 of 3 rows is 66.667, 1 of 3 is 33.333.
    - "sex": male, female, female, so 2 distinct, top "female", 2 of 3.
    - "alone": True, False, True, so 2 distinct, top True, 2 of 3.
    - "deck": B, missing, C, so 2 distinct; B and C tie, B sorts first, 1 of 3.
    - "ticket": A1, A2, A3, so 3 distinct, top "A1", 1 of 3.
    - "country": UK in all three, 100%.
    - "cabin": all missing, so 0 distinct and no top.
    - "klass": Third, First, Third, so 2 distinct, top "Third", 2 of 3.
    """
    return pd.DataFrame(
        {
            "column": ["sex", "alone", "deck", "ticket", "country", "cabin", "klass"],
            "n_unique": [2, 2, 2, 3, 1, 0, 2],
            "top": ["female", True, "B", "A1", "UK", None, "Third"],
            "top_pct": [66.667, 66.667, 33.333, 33.333, 100.0, NAN, 66.667],
            "n_rare": [0, 0, 0, 0, 0, 0, 0],
        }
    )


# n_rare of PASSENGERS with rare_pct=25: the levels each held by less than
# 25% of the 10 rows, so by 2 rows or fewer.
# - "sex" 5 and 5, "alone" 6 and 4, "country" 10: none.
# - "deck": B 4, C 2, E 1 (the 3 missing are not a level): C and E, 2.
# - "ticket": ten levels of 1 row each: 10.
# - "cabin": no levels: 0.
# - "klass": Third 5, First 3, Second 2: Second, 1.
# With the default rare_pct=1, no level of 10 rows is rare: every level holds 10% or more.
PASSENGERS_RARE_AT_25 = {
    "sex": 0,
    "alone": 0,
    "deck": 2,
    "ticket": 10,
    "country": 0,
    "cabin": 0,
    "klass": 1,
}

# Two hundred rows for n_rare with the default rare_pct=1, so a level is
# rare when it holds fewer than 2 rows.
# - "source": web 150, store 47, fax 1, post 1, missing 1. fax and post
#   each hold 0.5% of all rows: 2 rare levels.
# - "plan": basic 100, pro 98, plus 2. plus holds exactly 1%, which is not
#   less than 1%: no rare levels.
RARE = {
    "source": ["web"] * 150 + ["store"] * 47 + ["fax", "post", None],
    "plan": ["basic"] * 100 + ["pro"] * 98 + ["plus"] * 2,
}


# Eight shirts in a category column whose declared order (small, medium,
# large) differs from alphabetical order (large, medium, small).
# "small" and "large" tie with 3 each, "medium" has 2. Ties go to the value
# that sorts first as text, whatever the declared order: top is "large", 37.5%.
SIZES = ["small", "large", "small", "medium", "large", "small", "large", "medium"]
SIZE_ORDER = ["small", "medium", "large"]


def shirts(library):
    """SIZES as a "size" column in SIZE_ORDER, for library ("pandas" or "polars").

    pandas gets an ordered category column; polars an Enum, which keeps its
    declared order, as a pandas category does.
    """
    if library == "pandas":
        return pd.DataFrame({"size": pd.Categorical(SIZES, categories=SIZE_ORDER, ordered=True)})
    return pl.DataFrame({"size": pl.Series(SIZES, dtype=pl.Enum(SIZE_ORDER))})


# --- numeric_summary ---------------------------------------------------------

# Ten rows with every kind of column, for the numeric summary.
# - "visits" (int) has three zeros and eight distinct values.
# - "price" (float) has one null (row 2) and one NaN (row 5), so 8 present
#   values, two of them zero and six distinct.
# - "constant" (int) is 7 in every row.
# - "unrecorded" (float) is missing in every row (null and NaN).
# - "member" (bool), "joined" (datetime) and "city" (string) are not numeric.
NUMBERS = {
    "visits": [0, 1, 2, 0, 3, 4, 0, 5, 6, 9],
    "price": [1.5, 2.5, None, 0.0, 4.5, NAN, 2.5, 6.5, 0.0, 8.5],
    "constant": [7] * 10,
    "unrecorded": [NAN, None] * 5,
    "member": [True, False, True, True, False, False, True, False, True, True],
    "joined": [datetime(2024, 1, day) for day in range(1, 11)],
    "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Oslo", "Lima", "Kyiv", "Oslo", "Rome"],
}


def numbers_summary():
    """The numeric summary of NUMBERS with the default percentiles, worked by hand.

    visits sorted: 0 0 0 1 2 3 4 5 6 9. Sum 30, mean 3. Squared deviations
    sum to 82, so std = sqrt(82 / 9). Linear percentiles sit at position 9p
    in the sorted values: 25% at 2.25 -> 0.25, 50% at 4.5 -> 2.5,
    75% at 6.75 -> 4.75.

    price present, sorted: 0 0 1.5 2.5 2.5 4.5 6.5 8.5. Sum 26, mean 3.25.
    Squared deviations sum to 65, so std = sqrt(65 / 7). Positions 7p:
    25% at 1.75 -> 1.125, 50% at 3.5 -> 2.5, 75% at 5.25 -> 5.0.

    skew is the sample skewness, n / ((n - 1)(n - 2)) times the sum of the
    cubed deviations over std cubed. visits' deviations from 3 cube to
    -27 -8 -1 -27 0 1 -27 8 27 216, summing to 162: skew = 10 / 72 * 162
    / (82 / 9) ** 1.5 = 22.5 / (82 / 9) ** 1.5. price's deviations from
    3.25 cube to a sum of 106.125: skew = 8 / 42 * 106.125 / (65 / 7) ** 1.5.
    constant has no spread, so its skew is 0, as pandas gives it.

    n_outliers counts values beyond 1.5 interquartile ranges of the
    quartiles. visits: 25% 0.25, 75% 4.75, so the range is 4.5 and the
    fences -6.5 and 11.5: none. price: 1.125 and 5.0, range 3.875, fences
    -4.6875 and 10.8125: none.
    """
    rows = {
        "visits": [10, 3.0, math.sqrt(82 / 9), 0, 0.25, 2.5, 4.75, 9, 3, 8, 22.5 / (82 / 9) ** 1.5, 0],
        "price": [8, 3.25, math.sqrt(65 / 7), 0, 1.125, 2.5, 5.0, 8.5, 2, 6, 8 / 42 * 106.125 / (65 / 7) ** 1.5, 0],
        "constant": [10, 7, 0, 7, 7, 7, 7, 7, 0, 1, 0.0, 0],
        "unrecorded": [0, NAN, NAN, NAN, NAN, NAN, NAN, NAN, 0, 0, NAN, 0],
    }
    columns = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "n_zeros", "n_unique", "skew", "n_outliers"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def numbers_display():
    """The numeric summary of NUMBERS as displayed, worked by hand.

    The column names move from the index into a ``column`` column, count is
    a whole number, and floats are rounded to 3 decimals: visits' std,
    sqrt(82 / 9) = 3.01846..., shows as 3.018, and price's,
    sqrt(65 / 7) = 3.04725..., as 3.047. visits' skew,
    22.5 / 27.5015... = 0.81814..., shows as 0.818, and price's,
    0.19048 * 106.125 / 28.2959... = 0.71439..., as 0.714.
    """
    return pd.DataFrame(
        {
            "column": ["visits", "price", "constant", "unrecorded"],
            "count": [10, 8, 10, 0],
            "mean": [3.0, 3.25, 7.0, NAN],
            "std": [3.018, 3.047, 0.0, NAN],
            "min": [0.0, 0.0, 7.0, NAN],
            "25%": [0.25, 1.125, 7.0, NAN],
            "50%": [2.5, 2.5, 7.0, NAN],
            "75%": [4.75, 5.0, 7.0, NAN],
            "max": [9.0, 8.5, 7.0, NAN],
            "n_zeros": [3, 2, 0, 0],
            "n_unique": [8, 6, 1, 0],
            "skew": [0.818, 0.714, 0.0, NAN],
            "n_outliers": [0, 0, 0, 0],
        }
    )


# Eight rows for skew and n_outliers, one column per case to check.
# Quartiles are linear: 25% sits at position 1.75 and 75% at 5.25 of the
# eight sorted values (positions 0 to 7).
# - "right_tail": seven 0s and one 8. Mean 1; deviations seven -1s and a 7,
#   so squared deviations sum to 56 and std = sqrt(8); cubed deviations sum
#   to -7 + 343 = 336. skew = 8 / (7 * 6) * 336 / 8 ** 1.5 = 2 * sqrt(2).
#   Both quartiles are 0, so the range is 0 and the 8 is an outlier: 1.
# - "left_tail": the mirror, one -8 and seven 0s: skew -2 * sqrt(2), 1
#   outlier, below the first quartile.
# - "even": 1 to 8, as far below the mean as above it, so skew 0.
#   25% 2.75, 75% 6.25, range 3.5, fences -2.5 and 11.5: no outliers.
# - "spike": 1 to 7, then 30, far above the rest. The quartiles and fences
#   are those of "even", and 30 is above 11.5: 1 outlier.
# - "on_fence": 1 to 7, then 11.5, exactly on the upper fence, which is
#   not beyond it: no outliers.
# - "constant": 7 in every row: skew 0, as pandas gives it, no outliers.
# - "pair": two values, 5 and 6, too few for a skew: missing, no outliers.
# - "unrecorded": missing in every row (null and NaN): skew missing, no outliers.
TAILS = {
    "right_tail": [0, 0, 0, 0, 0, 0, 0, 8],
    "left_tail": [-8, 0, 0, 0, 0, 0, 0, 0],
    "even": [1, 2, 3, 4, 5, 6, 7, 8],
    "spike": [1, 2, 3, 4, 5, 6, 7, 30],
    "on_fence": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 11.5],
    "constant": [7] * 8,
    "pair": [5.0, 6.0] + [None] * 6,
    "unrecorded": [NAN, None] * 4,
}

TAILS_SKEW = {
    "right_tail": 2 * math.sqrt(2),
    "left_tail": -2 * math.sqrt(2),
    "even": 0.0,
    "constant": 0.0,
    "pair": NAN,
    "unrecorded": NAN,
}

TAILS_OUTLIERS = {
    "right_tail": 1,
    "left_tail": 1,
    "even": 0,
    "spike": 1,
    "on_fence": 0,
    "constant": 0,
    "pair": 0,
    "unrecorded": 0,
}


# --- level_counts ------------------------------------------------------------

# Ten rows with one column per kind of level to check. With top_n=2:
# - "colour" (string): red 4, blue 2, green 2, yellow 1, missing 1. blue and
#   green tie and blue sorts first, so the levels are red 4 (40%), blue 2
#   (20%), (other) 3 (green and yellow, 30%), then (missing) 1 (10%), shown
#   though it is rarer than the top values.
# - "score" (float): 1.5 three times; -0.0 once, then 0.0 twice, so three
#   zeros, shown as "0.0" though -0.0 comes first; 2.25 twice; one NaN and one null, both missing.
#   0.0 and 1.5 tie at 3 and "0.0" sorts first: 0.0 3, 1.5 3, (other) 2,
#   (missing) 2.
# - "visits" (int): 3 four times, 1 three times, 2 twice, 0 once:
#   3 4, 1 3, (other) 3.
# - "member" (bool): True 7, False 3, so no (other) and no (missing).
# - "joined" (datetime): 1 Jan 2024 six times, 1 Feb 2024 09:30 three times,
#   one missing; shown as text, "2024-01-01 00:00:00" and "2024-02-01 09:30:00".
# - "notes": missing in every row, so one level, (missing) 10 (100%).
LEVELS = {
    "colour": ["red", "blue", "red", "green", None, "red", "blue", "green", "yellow", "red"],
    "score": [1.5, -0.0, 0.0, 1.5, 2.25, NAN, 0.0, 1.5, None, 2.25],
    "visits": [3, 1, 3, 2, 3, 1, 0, 3, 2, 1],
    "member": [True, False, True, True, False, True, True, False, True, True],
    "joined": [datetime(2024, 1, 1)] * 6 + [datetime(2024, 2, 1, 9, 30)] * 3 + [None],
    "notes": [None] * 10,
}


def level_table(rows):
    """Build a level_counts table from (column, level, n, pct) rows, with its dtypes."""
    table = pd.DataFrame(rows, columns=["column", "level", "n", "pct"])
    return table.astype({"column": "object", "level": "object", "n": "int64", "pct": "float64"})


def levels_top_2():
    """The level counts of LEVELS with top_n=2, worked by hand above (pct of 10 rows)."""
    return level_table(
        [
            ("colour", "red", 4, 40.0),
            ("colour", "blue", 2, 20.0),
            ("colour", "(other)", 3, 30.0),
            ("colour", "(missing)", 1, 10.0),
            ("score", "0.0", 3, 30.0),
            ("score", "1.5", 3, 30.0),
            ("score", "(other)", 2, 20.0),
            ("score", "(missing)", 2, 20.0),
            ("visits", "3", 4, 40.0),
            ("visits", "1", 3, 30.0),
            ("visits", "(other)", 3, 30.0),
            ("member", "True", 7, 70.0),
            ("member", "False", 3, 30.0),
            ("joined", "2024-01-01 00:00:00", 6, 60.0),
            ("joined", "2024-02-01 09:30:00", 3, 30.0),
            ("joined", "(missing)", 1, 10.0),
            ("notes", "(missing)", 10, 100.0),
        ]
    )


def first_three_levels_display():
    """The level counts of the first three rows of LEVELS (default top_n), as displayed.

    The index is a plain 0..n, so no index column is added, and pct is
    rounded to 3 decimals: 2 of 3 rows is 66.667, 1 of 3 is 33.333.
    - "colour": red, blue, red, so red 2, blue 1.
    - "score": 1.5, -0.0, 0.0, so 0.0 2, 1.5 1.
    - "visits": 3, 1, 3, so 3 2, 1 1.
    - "member": True, False, True, so True 2, False 1.
    - "joined": 1 Jan 2024 three times.
    - "notes": all missing.
    """
    return pd.DataFrame(
        {
            "column": [
                "colour",
                "colour",
                "score",
                "score",
                "visits",
                "visits",
                "member",
                "member",
                "joined",
                "notes",
            ],
            "level": [
                "red",
                "blue",
                "0.0",
                "1.5",
                "3",
                "1",
                "True",
                "False",
                "2024-01-01 00:00:00",
                "(missing)",
            ],
            "n": [2, 1, 2, 1, 2, 1, 2, 1, 3, 3],
            "pct": [66.667, 33.333, 66.667, 33.333, 66.667, 33.333, 66.667, 33.333, 100.0, 100.0],
        }
    )


# --- cross_table -------------------------------------------------------------

# Ten rows for the cross table, read with top_n=2 (and n_buckets=2 for "age").
# - "colour": red 4, blue 2, then green and yellow, so (other) 2; missing 2.
#   Levels: red, blue, (other), (missing).
# - "size": S 4, M 3, then L and XL, so (other) 2; missing 1.
#   Levels: S, M, (other), (missing).
# - "age": 1 to 10, more than 2 values, so 2 equal-frequency buckets:
#   (0.999, 5.5] holds rows 0-4 and (5.5, 10.0] holds rows 5-9.
# - "joined": a date column, which cannot be crossed.
#
# Each row's (colour, size) levels:
#   0 red S        5 (missing) M
#   1 red M        6 blue (missing)
#   2 blue S       7 red (other)
#   3 red (other)  8 (other) S
#   4 (other) S    9 (missing) M
# Counted, colour down and size across (S, M, (other), (missing)):
#   red        1 1 2 0   (rows) 4
#   blue       1 0 0 1   (rows) 2
#   (other)    2 0 0 0   (rows) 2
#   (missing)  0 2 0 0   (rows) 2
#   size total 4 3 2 1   (rows) 10
CROSS = {
    "colour": ["red", "red", "blue", "red", "green", None, "blue", "red", "yellow", None],
    "size": ["S", "M", "S", "L", "S", "M", None, "XL", "S", "M"],
    "age": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "joined": [datetime(2024, 1, 1)] * 10,
}

COLOUR_LEVELS = ["red", "blue", "(other)", "(missing)"]
SIZE_LEVELS = ["S", "M", "(other)", "(missing)"]


def cross(row, columns, rows):
    """Build an expected cross table from (level, n, cell, cell, ...) rows.

    Indexed by the levels, with the index named row; the row count,
    ``(rows)``, comes first, then one column per name in columns.
    """
    index = pd.Index([level for level, *_ in rows], name=row)
    return pd.DataFrame([cells for _, *cells in rows], index=index, columns=["(rows)"] + columns)


def colour_by_size_counts():
    """The cross table of CROSS, colour down and size across, as counts (worked above)."""
    return cross(
        "colour",
        SIZE_LEVELS,
        [
            ("red", 4, 1, 1, 2, 0),
            ("blue", 2, 1, 0, 0, 1),
            ("(other)", 2, 2, 0, 0, 0),
            ("(missing)", 2, 0, 2, 0, 0),
        ],
    )


def colour_by_size_row_pct():
    """The cross table of CROSS, colour down and size across, as percents of each row's count.

    Each count over its row's count, ``(rows)``: red 1, 1, 2, 0 of 4; blue 1, 0, 0, 1 of 2;
    (other) 2 of 2 in S; (missing) 2 of 2 in M. Each row adds up to 100.
    """
    return cross(
        "colour",
        SIZE_LEVELS,
        [
            ("red", 4, 25.0, 25.0, 50.0, 0.0),
            ("blue", 2, 50.0, 0.0, 0.0, 50.0),
            ("(other)", 2, 100.0, 0.0, 0.0, 0.0),
            ("(missing)", 2, 0.0, 100.0, 0.0, 0.0),
        ],
    )


def colour_by_size_column_pct():
    """The cross table of CROSS, colour down and size across, as percents of each size level's rows.

    Each count over its column's total (S 4, M 3, (other) 2, (missing) 1):
    S is 1, 1, 2, 0 of 4; M is 1 and 2 of 3; (other) is 2 of 2 for red;
    (missing) is 1 of 1 for blue. Each column adds up to 100; ``(rows)`` stays a count.
    """
    return cross(
        "colour",
        SIZE_LEVELS,
        [
            ("red", 4, 25.0, 100 / 3, 100.0, 0.0),
            ("blue", 2, 25.0, 0.0, 0.0, 100.0),
            ("(other)", 2, 50.0, 0.0, 0.0, 0.0),
            ("(missing)", 2, 0.0, 200 / 3, 0.0, 0.0),
        ],
    )


def colour_by_size_column_pct_display():
    """colour_by_size_column_pct as displayed.

    The colour levels move from the index into a ``colour`` column, and the
    percents are rounded to 3 decimals: 1 of 3 is 33.333, 2 of 3 is 66.667.
    """
    return pd.DataFrame(
        {
            "colour": COLOUR_LEVELS,
            "(rows)": [4, 2, 2, 2],
            "S": [25.0, 25.0, 50.0, 0.0],
            "M": [33.333, 0.0, 0.0, 66.667],
            "(other)": [100.0, 0.0, 0.0, 0.0],
            "(missing)": [0.0, 100.0, 0.0, 0.0],
        }
    )


def colour_by_size_all_pct():
    """The cross table of CROSS, colour down and size across, as percents of all 10 rows.

    Each count over 10: a count of 1 is 10, of 2 is 20. The whole table adds
    up to 100; ``(rows)`` stays a count.
    """
    return cross(
        "colour",
        SIZE_LEVELS,
        [
            ("red", 4, 10.0, 10.0, 20.0, 0.0),
            ("blue", 2, 10.0, 0.0, 0.0, 10.0),
            ("(other)", 2, 20.0, 0.0, 0.0, 0.0),
            ("(missing)", 2, 0.0, 20.0, 0.0, 0.0),
        ],
    )


def age_by_colour_counts():
    """The cross table of CROSS, age in 2 buckets down and colour (top_n=2) across, as counts.

    (0.999, 5.5] holds rows 0-4: red, red, blue, red, green, so red 3,
    blue 1, (other) 1. (5.5, 10.0] holds rows 5-9: missing, blue, red,
    yellow, missing, so red 1, blue 1, (other) 1, (missing) 2.
    """
    return cross(
        "age",
        COLOUR_LEVELS,
        [
            ("(0.999, 5.5]", 5, 3, 1, 1, 0),
            ("(5.5, 10.0]", 5, 1, 1, 1, 2),
        ],
    )


# A cross table longer than pandas' 60 rows and wider than its 20 columns,
# to check that a table is shown whole: 70 row levels (r00 to r69) crossed
# with 25 column levels (c00 to c24), one row per pair. Every level has the
# same rows, so the levels come in text order, and each cell holds 1 of its
# row level's 25 rows: 4.0% of the row.
WIDE_ROW_LEVELS = [f"r{i:02d}" for i in range(70)]
WIDE_COLUMN_LEVELS = [f"c{j:02d}" for j in range(25)]
WIDE_CROSS = {
    "row": [row for row in WIDE_ROW_LEVELS for _ in WIDE_COLUMN_LEVELS],
    "column": [column for _ in WIDE_ROW_LEVELS for column in WIDE_COLUMN_LEVELS],
}


def wide_cross_display():
    """The display form of WIDE_CROSS's cross table with top_n=100, row down and column across (worked above)."""
    table = pd.DataFrame({"row": WIDE_ROW_LEVELS, "(rows)": 25})
    for level in WIDE_COLUMN_LEVELS:
        table[level] = 4.0
    return table


# Four sizes so near the largest float that rounding a bucket edge for its
# label overflows to inf, at every number of digits, with numpy's overflow
# warning. In 2 buckets both labels are "(inf, inf]", and as pd.qcut does,
# the two buckets make one level of all 4 rows: red 2, blue 2.
HUGE = {
    "size": [2e305, 4e305, 6e305, 8e305],
    "colour": ["red", "blue", "red", "blue"],
}
HUGE_OVERFLOW = "ignore:overflow encountered in multiply:RuntimeWarning"


# --- similar_levels ----------------------------------------------------------

# Fourteen rows for similar_levels. A level's shared form is its text
# lowercased, each run of characters other than letters and digits made one
# space, then stripped of spaces at the ends.
# - "source" (string), with one missing value, which is not a level:
#   - "Web Search" 3, "web-search" 2 and "WEB_SEARCH " 1 differ by case,
#     punctuation and a space at the end: one group, "web search", 6 rows.
#   - "social media" 1 and "Social  Media" 1 (two spaces) share "social
#     media"; "friend" 1 and " Friend" 1 (a space at the start) share
#     "friend". Both groups have 2 rows, so "friend" (sorts first) comes
#     first, though "social media" appears first in the data. Within each,
#     the levels tie at 1 and the one that sorts first as text comes first:
#     " Friend" (a space sorts before letters), "Social  Media" (capitals
#     sort before small letters), though neither appears first in the data.
#   - "E-mail" ("e mail") and "email" do not match; "Podcast" matches nothing.
# - "plan" (category, with an unused category "BASIC" and one missing value):
#   "Basic" 6 and "basic" 1 make "basic", 7 rows; "Pro" 4 and "pro." 1 make
#   "pro", 5 rows; "Plus" matches nothing.
# - "member" (boolean): True and False never match.
# - "visits" (int) is not categorical.
# - "notes": missing in every row, so it has no levels.
SIMILAR = {
    "source": [
        "Web Search",
        "web-search",
        "Web Search",
        "WEB_SEARCH ",
        "web-search",
        "Web Search",
        "social media",
        "friend",
        "Social  Media",
        " Friend",
        "E-mail",
        "email",
        None,
        "Podcast",
    ],
    "plan": [
        "Basic",
        "Pro",
        "basic",
        "Basic",
        "Pro",
        "Pro",
        "pro.",
        "Basic",
        "Plus",
        "Basic",
        "Pro",
        "Basic",
        None,
        "Basic",
    ],
    "member": [True, False] * 7,
    "visits": list(range(1, 15)),
    "notes": [None] * 14,
}
PLAN_CATEGORIES = ["Pro", "pro.", "Plus", "basic", "Basic", "BASIC"]


def similar(library):
    """SIMILAR for library ("pandas" or "polars"), with "plan" a column that has an unused category.

    pandas gets "plan" as a category column; polars as an Enum column.
    """
    if library == "pandas":
        df = pd.DataFrame(SIMILAR)
        df["plan"] = pd.Categorical(df["plan"], categories=PLAN_CATEGORIES)
        return df
    return pl.DataFrame(SIMILAR).with_columns(pl.col("plan").cast(pl.Enum(PLAN_CATEGORIES)))


def similar_table(rows):
    """Build a similar_levels table from (column, shared_form, level, n) rows, with its dtypes."""
    table = pd.DataFrame(rows, columns=["column", "shared_form", "level", "n"])
    return table.astype({"column": "object", "shared_form": "object", "level": "object", "n": "int64"})


def similar_found():
    """The similar_levels table of SIMILAR, worked by hand above.

    The five groups come by their rows across both columns, most first:
    plan "basic" 7, source "web search" 6, plan "pro" 5, then source's
    "friend" 2 and "social media" 2. Eleven rows.
    """
    return similar_table(
        [
            ("plan", "basic", "Basic", 6),
            ("plan", "basic", "basic", 1),
            ("source", "web search", "Web Search", 3),
            ("source", "web search", "web-search", 2),
            ("source", "web search", "WEB_SEARCH ", 1),
            ("plan", "pro", "Pro", 4),
            ("plan", "pro", "pro.", 1),
            ("source", "friend", " Friend", 1),
            ("source", "friend", "friend", 1),
            ("source", "social media", "Social  Media", 1),
            ("source", "social media", "social media", 1),
        ]
    )


# Groups of similar levels tied on rows across two columns, in six rows.
# - "first": "X" 2 and "x" 1 make "x", 3 rows; "Y" 1 and "y" 1 make "y", 2
#   rows; "q" matches nothing.
# - "second": "Z" 2 and "z" 1 make "z", 3 rows; "W" 1 and "w" 1 make "w", 2
#   rows; one value is missing.
# "x" and "z" tie at 3 rows, and "y" and "w" at 2: each tie goes to the
# earlier column, so "first"'s group comes first, though "w" sorts before
# "y" as text.
SIMILAR_TIES = {
    "first": ["X", "x", "Y", "X", "y", "q"],
    "second": ["z", "Z", "W", "w", "Z", None],
}


def similar_ties_found():
    """The similar_levels table of SIMILAR_TIES, worked by hand above."""
    return similar_table(
        [
            ("first", "x", "X", 2),
            ("first", "x", "x", 1),
            ("second", "z", "Z", 2),
            ("second", "z", "z", 1),
            ("first", "y", "Y", 1),
            ("first", "y", "y", 1),
            ("second", "w", "W", 1),
            ("second", "w", "w", 1),
        ]
    )
