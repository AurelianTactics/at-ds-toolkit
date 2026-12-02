"""Shared hand-built DataFrames for the EDA tests.

Each frame exists as a pandas and a polars version built from the same data,
so the expected values worked out by hand apply to both.
"""

import math
from datetime import datetime

import matplotlib

# Plot tests draw with matplotlib's non-interactive Agg backend. It is chosen
# before pyplot is imported anywhere, so no window ever opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test so figures do not pile up."""
    yield
    plt.close("all")


NAN = float("nan")

# Ten passengers, small enough to check by hand.
# - Rows 1, 3 and 6 are identical, so there are 2 duplicate rows.
# - "age" has one missing value (row 4), so 9 non-missing.
# - "fare" has one null (row 5) and one NaN (row 7), so 8 non-missing.
# - "notes" is missing in every row, so 0 non-missing.
PEOPLE = {
    "name": ["Ann", "Bob", "Cat", "Bob", "Dan", "Eve", "Bob", "Fay", "Gus", "Hal"],
    "age": [34, 51, 29, 51, None, 42, 51, 38, 25, 60],
    "fare": [7.25, 71.3, 8.05, 71.3, 13.0, None, 71.3, NAN, 7.9, 53.1],
    "survived": [True, False, True, False, True, False, False, True, False, True],
    "notes": [None] * 10,
}


@pytest.fixture
def people_pd():
    return pd.DataFrame(PEOPLE)


@pytest.fixture
def people_pl():
    return pl.DataFrame(PEOPLE)


@pytest.fixture
def empty_pd():
    """The people columns with no rows."""
    return pd.DataFrame(PEOPLE).head(0)


@pytest.fixture
def empty_pl():
    """The people columns with no rows."""
    return pl.DataFrame(PEOPLE).head(0)


@pytest.fixture
def single_row_pd():
    """The first person only."""
    return pd.DataFrame(PEOPLE).head(1)


@pytest.fixture
def single_row_pl():
    """The first person only."""
    return pl.DataFrame(PEOPLE).head(1)


# Six readings that use sentinels for missing: -999 for numbers, "" for text.
# Counting na_values=[-999, ""] as missing:
# - "code" (integers) has two -999s, so 2 missing.
# - "label" (strings) has one "" and one null, so 2 missing.
# - "score" (floats) has one -999.0, one NaN and one null, so 3 missing.
# - "flag" (booleans) has nothing missing.
# Without na_values only the null and NaN count: "label" 1, "score" 2.
SENTINELS = {
    "code": [1, -999, 3, 4, -999, 6],
    "label": ["a", "", "b", None, "c", "d"],
    "score": [0.5, -999.0, NAN, 1.5, None, 2.5],
    "flag": [True, False, True, True, False, False],
}


@pytest.fixture
def sentinels_pd():
    return pd.DataFrame(SENTINELS)


@pytest.fixture
def sentinels_pl():
    return pl.DataFrame(SENTINELS)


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


@pytest.fixture
def passengers_pd():
    df = pd.DataFrame(PASSENGERS)
    df["klass"] = df["klass"].astype("category")
    return df


@pytest.fixture
def passengers_pl():
    return pl.DataFrame(PASSENGERS).with_columns(pl.col("klass").cast(pl.Categorical))


# Eight shirts in a category column whose declared order (small, medium,
# large) differs from alphabetical order (large, medium, small).
# "small" and "large" tie with 3 each, "medium" has 2. Ties go to the value
# that sorts first as text, whatever the declared order: top is "large", 37.5%.
SIZES = ["small", "large", "small", "medium", "large", "small", "large", "medium"]
SIZE_ORDER = ["small", "medium", "large"]


@pytest.fixture
def shirts_pd():
    return pd.DataFrame({"size": pd.Categorical(SIZES, categories=SIZE_ORDER, ordered=True)})


@pytest.fixture
def shirts_pl():
    # A polars Enum keeps its declared order, as a pandas category does.
    return pl.DataFrame({"size": pl.Series(SIZES, dtype=pl.Enum(SIZE_ORDER))})


# --- numeric_summary -------------------------------------------------------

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


@pytest.fixture
def numbers_pd():
    return pd.DataFrame(NUMBERS)


@pytest.fixture
def numbers_pl():
    return pl.DataFrame(NUMBERS)


@pytest.fixture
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


# --- correlations ---------------------------------------------------------------

# Five rows whose Pearson correlations come out as round numbers.
# The column names sort in the reverse of dataset order, so a column_a
# chosen alphabetically would show up as wrong.
# "x" deviates from its mean (3) by -2 -1 0 1 2, "pos" by 0 -2 -1 2 1 and
# "neg" by 2 1 0 -2 -1; each column's squared deviations sum to 10, so
# each correlation is (sum of products of deviations) / 10:
# - x, pos:   0 + 2 + 0 + 2 + 2 =  6, so  0.6
# - x, neg:  -4 - 1 + 0 - 2 - 2 = -9, so -0.9
# - pos, neg: 0 - 2 + 0 - 4 - 1 = -7, so -0.7
# Ranked by strength: (x, neg) -0.9, (pos, neg) -0.7, (x, pos) 0.6.
RANKED = {
    "x": [1, 2, 3, 4, 5],
    "pos": [3, 1, 2, 5, 4],
    "neg": [5, 4, 3, 1, 2],
}


@pytest.fixture
def ranked_pd():
    return pd.DataFrame(RANKED)


@pytest.fixture
def ranked_pl():
    return pl.DataFrame(RANKED)


# Six rows with missing values in different rows of different columns.
# Each pair uses only the rows where both of its values are present:
# - x, y uses rows 0-3: x 1 2 3 4 and y 2 1 4 3. Both deviate from 2.5 with
#   squares summing to 5, products sum to 3, so 3 / 5 = 0.6.
# - x, z uses rows 1-4: x 2 3 4 5 and z 5 4 3 2, so -1.
# - y, z uses rows 1, 2, 3 and 5: y 1 4 3 6 (mean 3.5, squares sum 13) and
#   z 5 4 3 1 (mean 3.25, squares sum 8.75), products sum to -9.5,
#   so -9.5 / sqrt(13 * 8.75), about -0.89.
# Dropping every row with any missing value would leave only rows 1-3 and
# give different numbers. In polars, x holds a NaN while y and z hold nulls.
GAPS = {
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, NAN],
    "y": [2, 1, 4, 3, None, 6],
    "z": [None, 5, 4, 3, 2, 1],
}


@pytest.fixture
def gaps_pd():
    return pd.DataFrame(GAPS)


@pytest.fixture
def gaps_pl():
    return pl.DataFrame(GAPS)


# --- distribution plots ------------------------------------------------------

# Twelve numeric columns, x0 to x11, of ten rows each: enough for a grid of
# several rows of panels.
WIDE = {f"x{i}": [float(i * row) for row in range(10)] for i in range(12)}


@pytest.fixture
def wide_pd():
    return pd.DataFrame(WIDE)


@pytest.fixture
def wide_pl():
    return pl.DataFrame(WIDE)


# --- plot_numeric_by_target --------------------------------------------------

# Ten passengers with two possible targets: "survived" (integers 0/1) and
# "klass" (strings, missing in rows 2 and 7; "second" has a single row).
# "name" is not numeric, so it is never a feature.
#
# Target "survived": the features are age and fare.
# - age,  class 0 (rows 0 2 5 6 8): 20 40 22 24 26, mean 132/5 = 26.4, median 24.
# - age,  class 1 (rows 1 3 4 7 9): 30 50 60 33 41, mean 214/5 = 42.8, median 41.
# - fare, class 0: 10 30 6 8 2, mean 56/5 = 11.2, median 8.
# - fare, class 1: null 40 NaN 20 50, so 40 20 50, mean 110/3, median 40.
#
# Target "klass" (rows 2 and 7 left out): the features are survived, age and fare.
# - first  (rows 0 3 8):   survived 0 1 0, age 20 50 26, fare 10 40 2.
# - second (row 4):        survived 1, age 60, fare NaN (no values, so no mean).
# - third  (rows 1 5 6 9): survived 1 0 0 1, age 30 22 24 41, fare null 6 8 50.
BY_TARGET = {
    "survived": [0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
    "klass": ["first", "third", None, "first", "second", "third", "third", None, "first", "third"],
    "age": [20, 30, 40, 50, 60, 22, 24, 33, 26, 41],
    "fare": [10.0, None, 30.0, 40.0, NAN, 6.0, 8.0, 20.0, 2.0, 50.0],
    "name": ["Ann", "Bob", "Cat", "Dan", "Eve", "Fay", "Gus", "Hal", "Ivy", "Jon"],
}


@pytest.fixture
def by_target_pd():
    return pd.DataFrame(BY_TARGET)


@pytest.fixture
def by_target_pl():
    return pl.DataFrame(BY_TARGET)


@pytest.fixture
def by_survived():
    """The per-class table of BY_TARGET with target "survived", worked by hand."""
    return pd.DataFrame(
        {
            "feature": ["age", "age", "fare", "fare"],
            "class": [0, 1, 0, 1],
            "mean": [26.4, 42.8, 11.2, 110 / 3],
            "median": [24.0, 41.0, 8.0, 40.0],
        }
    )


@pytest.fixture
def by_klass():
    """The per-class table of BY_TARGET with target "klass", worked by hand.

    first:  survived mean 1/3, median 0; age mean 96/3 = 32, median 26;
            fare mean 52/3, median 10.
    second: survived 1; age 60; fare has no values, so mean and median are NaN.
    third:  survived mean 0.5, median 0.5; age mean 117/4 = 29.25, median 27;
            fare mean 64/3, median 8.
    """
    return pd.DataFrame(
        {
            "feature": ["survived"] * 3 + ["age"] * 3 + ["fare"] * 3,
            "class": ["first", "second", "third"] * 3,
            "mean": [1 / 3, 1.0, 0.5, 32.0, 60.0, 29.25, 52 / 3, NAN, 64 / 3],
            "median": [0.0, 1.0, 0.5, 26.0, 60.0, 27.0, 10.0, NAN, 8.0],
        }
    )
