"""Shared hand-built DataFrames for the EDA tests.

Each frame exists as a pandas and a polars version built from the same data,
so the expected values worked out by hand apply to both.
"""

import math
from datetime import datetime

import pandas as pd
import polars as pl
import pytest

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
