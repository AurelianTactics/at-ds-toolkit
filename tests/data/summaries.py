"""Hand-built data for the categorical and numeric summary tests, with expected values."""

import math
from datetime import datetime

import pandas as pd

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

# Eight shirts in a category column whose declared order (small, medium,
# large) differs from alphabetical order (large, medium, small).
# "small" and "large" tie with 3 each, "medium" has 2. Ties go to the value
# that sorts first as text, whatever the declared order: top is "large", 37.5%.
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
        }
    )


SIZES = ["small", "large", "small", "medium", "large", "small", "large", "medium"]
SIZE_ORDER = ["small", "medium", "large"]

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
    """
    rows = {
        "visits": [10, 3.0, math.sqrt(82 / 9), 0, 0.25, 2.5, 4.75, 9, 3, 8],
        "price": [8, 3.25, math.sqrt(65 / 7), 0, 1.125, 2.5, 5.0, 8.5, 2, 6],
        "constant": [10, 7, 0, 7, 7, 7, 7, 7, 0, 1],
        "unrecorded": [0, NAN, NAN, NAN, NAN, NAN, NAN, NAN, 0, 0],
    }
    columns = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "n_zeros", "n_unique"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def numbers_display():
    """The numeric summary of NUMBERS as displayed, worked by hand.

    The column names move from the index into a ``column`` column, count is
    a whole number, and floats are rounded to 3 decimals: visits' std,
    sqrt(82 / 9) = 3.01846..., shows as 3.018, and price's,
    sqrt(65 / 7) = 3.04725..., as 3.047.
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
        }
    )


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
                "colour", "colour", "score", "score", "visits", "visits",
                "member", "member", "joined", "notes",
            ],
            "level": [
                "red", "blue", "0.0", "1.5", "3", "1",
                "True", "False", "2024-01-01 00:00:00", "(missing)",
            ],
            "n": [2, 1, 2, 1, 2, 1, 2, 1, 3, 3],
            "pct": [66.667, 33.333, 66.667, 33.333, 66.667, 33.333, 66.667, 33.333, 100.0, 100.0],
        }
    )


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
        "Web Search", "web-search", "Web Search", "WEB_SEARCH ", "web-search", "Web Search",
        "social media", "friend", "Social  Media", " Friend", "E-mail", "email", None, "Podcast",
    ],
    "plan": [
        "Basic", "Pro", "basic", "Basic", "Pro", "Pro", "pro.",
        "Basic", "Plus", "Basic", "Pro", "Basic", None, "Basic",
    ],
    "member": [True, False] * 7,
    "visits": list(range(1, 15)),
    "notes": [None] * 14,
}
PLAN_CATEGORIES = ["Pro", "pro.", "Plus", "basic", "Basic", "BASIC"]


def similar_table(rows):
    """Build a similar_levels table from (column, shared_form, level, n) rows, with its dtypes."""
    table = pd.DataFrame(rows, columns=["column", "shared_form", "level", "n"])
    return table.astype({"column": "object", "shared_form": "object", "level": "object", "n": "int64"})


def similar_found():
    """The similar_levels table of SIMILAR, worked by hand above."""
    return similar_table(
        [
            ("source", "web search", "Web Search", 3),
            ("source", "web search", "web-search", 2),
            ("source", "web search", "WEB_SEARCH ", 1),
            ("source", "friend", " Friend", 1),
            ("source", "friend", "friend", 1),
            ("source", "social media", "Social  Media", 1),
            ("source", "social media", "social media", 1),
            ("plan", "basic", "Basic", 6),
            ("plan", "basic", "basic", 1),
            ("plan", "pro", "Pro", 4),
            ("plan", "pro", "pro.", 1),
        ]
    )
