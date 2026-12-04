"""Hand-built data for the target tests, with expected values."""

import pandas as pd

NAN = float("nan")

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
