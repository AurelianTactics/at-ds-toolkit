"""Shared hand-built DataFrames for the EDA tests.

Each frame exists as a pandas and a polars version built from the same data,
so the expected values worked out by hand apply to both.
"""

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
