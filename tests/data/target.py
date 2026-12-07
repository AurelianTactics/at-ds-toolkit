"""Hand-built data for the target tests, with expected values."""

from datetime import datetime

import numpy as np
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


def by_klass_display():
    """The per-class table of BY_TARGET with target "klass", as displayed.

    Rounded to 3 decimals: 1/3 shows as 0.333, 52/3 as 17.333, 64/3 as
    21.333. The table keeps its plain 0..n index, so no column is added.
    """
    return pd.DataFrame(
        {
            "feature": ["survived"] * 3 + ["age"] * 3 + ["fare"] * 3,
            "class": ["first", "second", "third"] * 3,
            "mean": [0.333, 1.0, 0.5, 32.0, 60.0, 29.25, 17.333, NAN, 21.333],
            "median": [0.0, 1.0, 0.5, 26.0, 60.0, 27.0, 10.0, NAN, 8.0],
        }
    )


# --- target_rate_table -------------------------------------------------------

# Eleven passengers. Row 10 has no target, so it is dropped before anything is
# counted: ten rows are left, five of them positive (rows 0 2 3 6 9), so the
# baseline target rate is 0.5. "survived" is 0/1 with a missing value, so
# pandas stores it as floats 0.0/1.0, which still count as 0/1.
#
# With top_n=2 and n_buckets=3:
# - "deck" (categorical): B rows 0 2 6, C rows 1 4 9, E row 5, D row 7,
#   missing rows 3 8. B and C tie on 3, B sorts first. E and D go to (other).
#   B: survived 1 1 1, rate 1. C: 0 0 1, rate 1/3. (other): 0 0, rate 0.
#   (missing): 1 0, rate 0.5.
# - "fare" (numeric, 9 distinct known values, NaN in row 4): equal-frequency
#   buckets of 2 4 6 8 10 12 14 16 18. The 1/3 and 2/3 quantiles sit at
#   positions 8/3 and 16/3 of the sorted values (counting from 0):
#   6 + 2/3 * 2 = 7.333... and 12 + 1/3 * 2 = 12.666..., shown to three
#   decimals. pandas widens the first edge by 0.001 to take in the smallest
#   value, so the first bucket is (1.999, 7.333].
#   (1.999, 7.333]:   2 4 6    (rows 0 2 3), survived 1 1 1, rate 1.
#   (7.333, 12.667]:  8 10 12  (rows 6 8 9), survived 1 0 1, rate 2/3.
#   (12.667, 18.0]:   14 16 18 (rows 7 5 1), survived 0 0 0, rate 0.
#   (missing): row 4, survived 0, rate 0.
#   Row 10's fare 30 would move the edges if its row were not dropped first.
# - "sibsp" (numeric, 3 distinct values, not more than n_buckets): its values
#   are the levels, in value order. 0: rows 0 2 5 6 9, survived 1 1 0 1 1,
#   rate 0.8. 1: rows 1 4 7, rate 0. 2: rows 3 8, survived 1 0, rate 0.5.
# - "alone" (boolean, so categorical): True rows 0 2 3 5 6, survived 1 1 1 0 1,
#   rate 0.8; False rows 1 4 7 8 9, survived 0 0 0 0 1, rate 0.2. They tie on
#   5 rows, and "False" sorts first as text.
# - "boarded" (datetime) is never a feature.
RATES = {
    "survived": [1, 0, 1, 1, 0, 0, 1, 0, 0, 1, None],
    "deck": ["B", "C", "B", None, "C", "E", "B", "D", None, "C", "B"],
    "fare": [2.0, 18.0, 4.0, 6.0, NAN, 16.0, 8.0, 14.0, 10.0, 12.0, 30.0],
    "sibsp": [0, 1, 0, 2, 1, 0, 0, 1, 2, 0, 2],
    "alone": [True, False, True, True, False, True, True, False, False, False, True],
    "boarded": [datetime(1912, 4, 10)] * 11,
}

# Four games with a True/False target "won"; True is the positive class.
# "hand": L rows 0 3 (won True True, rate 1), R rows 1 2 (False True, rate 0.5).
# L and R tie on 2 rows and L sorts first. Baseline: 3 of 4 won, rate 0.75.
GAMES = {
    "won": [True, False, True, True],
    "hand": ["L", "R", "R", "L"],
}


# Eight rows whose 3 equal-frequency buckets leave the middle one empty.
# "x" sorted is 0 0 1 1 1 2 5 9 (positions 0 to 7). The 1/3 quantile sits at
# position 7/3 = 2.33, between two 1s: 1.0. The 2/3 quantile sits at 14/3 =
# 4.67, between 1 (position 4) and 2 (position 5): 1 + 2/3 = 1.667. So the
# buckets are (-0.001, 1.0], (1.0, 1.667] and (1.667, 9.0], and no value lies
# above 1 and up to 1.667.
# (-0.001, 1.0]: 0 0 1 1 1, y 1 0 1 1 0, n 5 (62.5%), rate 3/5.
# (1.0, 1.667]:  no rows, n 0, rate 0 / 0 (missing).
# (1.667, 9.0]:  2 5 9, y 0 1 0, n 3 (37.5%), rate 1/3.
# Baseline: 4 of 8, rate 0.5.
EMPTY_BUCKET = {
    "y": [1, 0, 1, 1, 0, 0, 1, 0],
    "x": [0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 5.0, 9.0],
}

# Six rows whose numeric features hold -0.0 as well as 0.0. -0.0 equals 0.0
# but prints as "-0.0", so it is shown as 0.0: one level, never two.
# Baseline: y 1 0 1 0 1 0, 3 of 6, rate 0.5.
# With n_buckets=2:
# - "x" (2 distinct values, so each value is a level):
#   0.0: rows 0 1 2 (-0.0 0.0 0.0), y 1 0 1, n 3 (50%), rate 2/3.
#   1.0: rows 3 4 5, y 0 1 0, n 3 (50%), rate 1/3.
# - "z" (5 distinct values, so 2 equal-frequency buckets): sorted -2 -1 0 0 1 2,
#   the median sits between the two zeros: 0.0. The edges are -2, 0, 2, and
#   pandas widens the first by 0.001.
#   (-2.001, 0.0]: rows 0 1 2 3, y 1 0 1 0, n 4 (66.7%), rate 0.5.
#   (0.0, 2.0]:    rows 4 5, y 1 0, n 2 (33.3%), rate 0.5.
# Split by x (segments 0.0 = rows 0 1 2, 1.0 = rows 3 4 5), the rows of z:
#   (-2.001, 0.0]: in 0.0 rows 0 1 2 (y 1 0 1, rate 2/3); in 1.0 row 3 (y 0, rate 0).
#   (0.0, 2.0]:    in 0.0 no rows (n 0, rate missing); in 1.0 rows 4 5 (y 1 0, rate 0.5).
NEGATIVE_ZERO = {
    "y": [1, 0, 1, 0, 1, 0],
    "x": [-0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    "z": [-2.0, -1.0, -0.0, -0.0, 1.0, 2.0],
}


# 41 rows of awkward numeric features for the target_rate_table parity tests,
# which check that both packages make the same buckets with the same labels.
# The target "y" is 1 on every third row and missing in the last row.
# - "ties": 25 zeros, then 1 to 16, so many bucket edges repeat and are dropped.
# - "skew": 1.5 to the power 0 to 40, a long right tail.
# - "decimals": 0.1 * i, floats such as 0.30000000000000004.
# - "on_edges": 1 to 41; with 40 known rows the quantiles fall exactly on
#   values, where a last-bit difference in an edge moves a row.
# - "tiny": 0.00001 * i, labelled with significant digits rather than decimals.
# - "signs": +-0.37 * i, negative and positive.
# - "gaps": 0.25 * i with a null every 5th row and NaN every 7th.
AWKWARD = {
    "y": [1 if i % 3 == 0 else 0 for i in range(40)] + [None],
    "ties": [0] * 25 + list(range(1, 17)),
    "skew": [1.5**i for i in range(41)],
    "decimals": [0.1 * i for i in range(41)],
    "on_edges": list(range(1, 42)),
    "tiny": [0.00001 * i for i in range(41)],
    "signs": [-0.37 * i if i % 2 else 0.37 * i for i in range(41)],
    "gaps": [None if i % 5 == 0 else NAN if i % 7 == 0 else 0.25 * i for i in range(41)],
}


def random_numbers(seed):
    """A frame of 301 random rows for the parity tests, the same for the same seed.

    A 0/1 target "y" and four numeric features: normal floats on a random
    scale, small integers (many ties), cubed exponentials rounded to 2
    decimals (skewed, with ties) and values drawn from a few awkward floats.
    With 301 rows, 300 steps between the sorted values divide evenly by most
    numbers of buckets, so many quantiles fall exactly on a value.
    """
    rng = np.random.default_rng(seed)
    n = 301
    return {
        "y": rng.integers(0, 2, size=n).tolist(),
        "normal": (rng.normal(size=n) * 10.0 ** rng.integers(-4, 6)).tolist(),
        "small_integers": rng.integers(0, 20, size=n).tolist(),
        "skewed": np.round(rng.exponential(size=n) ** 3, 2).tolist(),
        "awkward_floats": rng.choice([0.1, 0.2, 0.3, 1 / 3, 7.25, 1e-5, 0.7], size=n).tolist(),
    }


def rate_table(rows):
    """A target rate table from (feature, level, n, pct_rows, n_positive, target_rate) rows."""
    features, levels, n, pct_rows, n_positive, target_rate = zip(*rows)
    index = pd.MultiIndex.from_arrays([list(features), list(levels)], names=["feature", "level"])
    table = pd.DataFrame(
        {
            "n": list(n),
            "pct_rows": list(pct_rows),
            "n_positive": list(n_positive),
            "target_rate": list(target_rate),
        },
        index=index,
    )
    return table.astype(
        {"n": "int64", "pct_rows": "float64", "n_positive": "int64", "target_rate": "float64"}
    )


def rates_table():
    """The target rate table of RATES with top_n=2 and n_buckets=3, worked by hand above."""
    return rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("deck", "B", 3, 30.0, 3, 1.0),
            ("deck", "C", 3, 30.0, 1, 1 / 3),
            ("deck", "(other)", 2, 20.0, 0, 0.0),
            ("deck", "(missing)", 2, 20.0, 1, 0.5),
            ("fare", "(1.999, 7.333]", 3, 30.0, 3, 1.0),
            ("fare", "(7.333, 12.667]", 3, 30.0, 2, 2 / 3),
            ("fare", "(12.667, 18.0]", 3, 30.0, 0, 0.0),
            ("fare", "(missing)", 1, 10.0, 0, 0.0),
            ("sibsp", "0", 5, 50.0, 4, 0.8),
            ("sibsp", "1", 3, 30.0, 0, 0.0),
            ("sibsp", "2", 2, 20.0, 1, 0.5),
            ("alone", "False", 5, 50.0, 1, 0.2),
            ("alone", "True", 5, 50.0, 4, 0.8),
        ]
    )


def rates_display():
    """The target rate table of RATES with top_n=2 and n_buckets=3, as displayed.

    feature and level move from the index into the first two columns, and
    target_rate is rounded to 3 decimals: 1/3 shows as 0.333, 2/3 as 0.667.
    """
    return pd.DataFrame(
        {
            "feature": ["(all rows)"] + ["deck"] * 4 + ["fare"] * 4 + ["sibsp"] * 3 + ["alone"] * 2,
            "level": [
                "(all rows)",
                "B",
                "C",
                "(other)",
                "(missing)",
                "(1.999, 7.333]",
                "(7.333, 12.667]",
                "(12.667, 18.0]",
                "(missing)",
                "0",
                "1",
                "2",
                "False",
                "True",
            ],
            "n": [10, 3, 3, 2, 2, 3, 3, 3, 1, 5, 3, 2, 5, 5],
            "pct_rows": [100.0, 30.0, 30.0, 20.0, 20.0, 30.0, 30.0, 30.0, 10.0, 50.0, 30.0, 20.0, 50.0, 50.0],
            "n_positive": [5, 3, 1, 0, 1, 3, 2, 0, 0, 4, 0, 1, 1, 4],
            "target_rate": [0.5, 1.0, 0.333, 0.0, 0.5, 1.0, 0.667, 0.0, 0.0, 0.8, 0.0, 0.5, 0.2, 0.8],
        }
    )


# --- target_rate_by_segment --------------------------------------------------

# Eleven passengers. Row 10 has no target, so it is dropped before anything is
# counted (its age 50 would move the age buckets if it were not): ten rows are
# left, five of them positive (rows 0 2 4 6 9), so the baseline rate is 0.5.
#
# row  y  sex  deck  age  pclass
#  0   1  f    A      5   1
#  1   0  m    B     10   3
#  2   1  f    A     15   1
#  3   0  m    C     20   3
#  4   1  f    -     25   2
#  5   0  m    A     30   3
#  6   1  m    B     35   1
#  7   0  f    D     40   2
#  8   0  m    -     45   3
#  9   1  f    B      -   1
#
# The rows of each level, with y:
# - sex:    f rows 0 2 4 7 9 (y 1 1 1 0 1, n 5, rate 0.8);
#           m rows 1 3 5 6 8 (y 0 0 0 1 0, n 5, rate 0.2). They tie on 5, "f" sorts first.
# - pclass: 1 rows 0 2 6 9 (y 1 1 1 1); 2 rows 4 7 (y 1 0); 3 rows 1 3 5 8
#           (y 0 0 0 0). pclass 2 has only f rows and pclass 3 only m rows.
# - age in 2 buckets: the known ages 5 10 ... 45 have median 25, so the edges
#   are 5, 25, 45 and the buckets (4.999, 25.0] (rows 0-4, y 1 0 1 0 1, n 5,
#   rate 0.6) and (25.0, 45.0] (rows 5-8, y 0 1 0 0, n 4, rate 0.25); then
#   (missing), row 9 (y 1, n 1, rate 1).
# - deck with its 2 most frequent values: A rows 0 2 5 (y 1 1 0, rate 2/3) and
#   B rows 1 6 9 (y 0 1 1, rate 2/3) tie on 3, A sorts first; (other) is C and
#   D, rows 3 7 (y 0 0, rate 0); (missing) rows 4 8 (y 1 0, rate 0.5).
# - "boarded" (datetime) is never a feature and cannot be the segment.
SEGMENTS = {
    "y": [1, 0, 1, 0, 1, 0, 1, 0, 0, 1, None],
    "sex": ["f", "m", "f", "m", "f", "m", "m", "f", "m", "f", "m"],
    "deck": ["A", "B", "A", "C", None, "A", "B", "D", None, "B", "A"],
    "age": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, NAN, 50.0],
    "pclass": [1, 3, 1, 3, 2, 3, 1, 2, 3, 1, 3],
    "boarded": [datetime(1912, 4, 10)] * 11,
}


def segment_table(segments, rows):
    """A target rate by segment table from hand-worked rows.

    segments names the column groups, "(all)" first. Each row is (feature,
    level), then n and target_rate for each group in that order.
    """
    index = pd.MultiIndex.from_tuples([row[:2] for row in rows], names=["feature", "level"])
    columns = pd.MultiIndex.from_product(
        [segments, ["n", "target_rate"]], names=["segment", "statistic"]
    )
    table = pd.DataFrame([row[2:] for row in rows], index=index, columns=columns)
    types = {column: "int64" if column[1] == "n" else "float64" for column in columns}
    return table.astype(types)


def by_sex_table():
    """SEGMENTS split by sex, with the rows of pclass, worked by hand above.

    pclass 1: f rows 0 2 9 (y 1 1 1), m row 6 (y 1).
    pclass 2: f rows 4 7 (y 1 0); no m rows, so n 0 and a missing rate.
    pclass 3: no f rows, so n 0 and a missing rate; m rows 1 3 5 8 (y 0 0 0 0).
    """
    return segment_table(
        ["(all)", "f", "m"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 5, 0.8, 5, 0.2),
            ("pclass", "1", 4, 1.0, 3, 1.0, 1, 1.0),
            ("pclass", "2", 2, 0.5, 2, 0.5, 0, NAN),
            ("pclass", "3", 4, 0.0, 0, NAN, 4, 0.0),
        ],
    )


def by_age_table():
    """SEGMENTS split by age in 2 buckets, with the rows of sex, worked by hand above.

    f (rows 0 2 4 7 9): first bucket rows 0 2 4 (y 1 1 1), second row 7 (y 0),
                        (missing) row 9 (y 1).
    m (rows 1 3 5 6 8): first bucket rows 1 3 (y 0 0), second rows 5 6 8
                        (y 0 1 0), no (missing) rows.
    """
    return segment_table(
        ["(all)", "(4.999, 25.0]", "(25.0, 45.0]", "(missing)"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 5, 0.6, 4, 0.25, 1, 1.0),
            ("sex", "f", 5, 0.8, 3, 1.0, 1, 0.0, 1, 1.0),
            ("sex", "m", 5, 0.2, 2, 0.0, 3, 1 / 3, 0, NAN),
        ],
    )


def by_deck_table():
    """SEGMENTS split by deck in 2 segments plus (other) and (missing), with the rows of sex.

    Worked by hand above.
    f (rows 0 2 4 7 9): A rows 0 2 (y 1 1), B row 9 (y 1), (other) row 7 (y 0),
                        (missing) row 4 (y 1).
    m (rows 1 3 5 6 8): A row 5 (y 0), B rows 1 6 (y 0 1), (other) row 3 (y 0),
                        (missing) row 8 (y 0).
    """
    return segment_table(
        ["(all)", "A", "B", "(other)", "(missing)"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 3, 2 / 3, 3, 2 / 3, 2, 0.0, 2, 0.5),
            ("sex", "f", 5, 0.8, 2, 1.0, 1, 1.0, 1, 0.0, 1, 1.0),
            ("sex", "m", 5, 0.2, 1, 0.0, 2, 0.5, 1, 0.0, 1, 0.0),
        ],
    )


def by_deck_display():
    """SEGMENTS split by deck (2 segments, (other), (missing)), rows of sex, as displayed.

    feature and level move from the index into the first two columns, each
    two-level header becomes one written ``segment | statistic``, the
    ``(all)`` group first, and target_rate is rounded to 3 decimals: 2/3
    shows as 0.667.
    """
    return pd.DataFrame(
        {
            "feature": ["(all rows)", "sex", "sex"],
            "level": ["(all rows)", "f", "m"],
            "(all) | n": [10, 5, 5],
            "(all) | target_rate": [0.5, 0.8, 0.2],
            "A | n": [3, 2, 1],
            "A | target_rate": [0.667, 1.0, 0.0],
            "B | n": [3, 1, 2],
            "B | target_rate": [0.667, 1.0, 0.5],
            "(other) | n": [2, 1, 1],
            "(other) | target_rate": [0.0, 0.0, 0.0],
            "(missing) | n": [2, 1, 1],
            "(missing) | target_rate": [0.5, 1.0, 0.0],
        }
    )


# --- plot_target_rate_by_segment ---------------------------------------------

# Eight rows with a low baseline: 2 of 8 have y 1, so 0.25. Level "a" of "f"
# (rows 0-5) has rate 0, far below it; level "b" (rows 6-7) has rate 1, far
# above it. "s" splits the rows into u and v.
LOW_BASELINE = {
    "y": [0, 0, 0, 0, 0, 0, 1, 1],
    "f": ["a", "a", "a", "a", "a", "a", "b", "b"],
    "s": ["u", "v", "u", "v", "u", "v", "u", "v"],
}

# Every target 0 or every target 1, so the baseline is 0 or 1 and every
# level's rate equals it.
NO_POSITIVES = {"y": [0, 0, 0, 0], "f": ["a", "a", "b", "b"], "s": ["u", "v", "u", "v"]}
ALL_POSITIVES = {"y": [1, 1, 1, 1], "f": ["a", "a", "b", "b"], "s": ["u", "v", "u", "v"]}


# --- rank_features -----------------------------------------------------------

# RATES ranked against survived with top_n=2 and n_buckets=3, on the levels
# rates_table shows. 10 rows have a known target, 5 in each class, so each
# level's expected count in each class is n / 2, and its share of
# chi-square, (n_positive - n/2)^2 / (n/2) + (n_negative - n/2)^2 / (n/2),
# is 4 * (n_positive - n/2)^2 / n. Cramér's V = sqrt(chi-square / 10).
# - deck: B 3 rows (3 positive), C 3 (1), (other) 2 (0), (missing) 2 (1).
#   4 * (1.5^2/3 + 0.5^2/3 + 1^2/2 + 0) = 4 * (0.75 + 1/12 + 0.5) = 16/3.
#   V = sqrt(16/30) = sqrt(8/15) = 0.730.
# - fare: 3 rows (3), 3 (2), 3 (0), (missing) 1 (0).
#   4 * (0.75 + 1/12 + 0.75 + 0.25) = 22/3. V = sqrt(22/30) = sqrt(11/15) = 0.856.
# - sibsp: 0 5 rows (4), 1 3 (0), 2 2 (1).
#   4 * (1.5^2/5 + 1.5^2/3 + 0) = 4 * (0.45 + 0.75) = 4.8. V = sqrt(0.48) = 0.693.
# - alone: False 5 rows (1), True 5 (4). 4 * (0.45 + 0.45) = 3.6. V = sqrt(0.36) = 0.6.
# auc, for the numeric features only, from the rows where the feature is present:
# - fare (row 4 missing): positives 2 4 6 8 12, negatives 18 16 14 10. Of the
#   5 * 4 = 20 pairs the positive is higher in one (12 > 10): 1/20 = 0.05.
# - sibsp: positives 0 0 2 0 0, negatives 1 1 0 1 2. Of the 25 pairs, each 0
#   ties one negative (0.5) and beats none: 4 * 0.5 = 2; the 2 beats four
#   and ties one: 4.5. auc = 6.5 / 25 = 0.26.
# iv, the information value: the sum of the feature's iv_part, worked level
# by level for the weight of evidence table below (see rates_woe):
# - fare:  1.2 ln 7 + 0.2 ln 2 + 0.2 ln 3 = 2.693
# - deck:  0.6 ln 7 + 0.2 ln 2 + 0.4 ln 5 = 1.950
# - sibsp: 0.6 ln 4 + 0.6 ln 7 = 1.999
# - alone: 1.2 ln 4 = 1.664
# Strongest first (by cramers_v): fare, deck, sibsp, alone.
def ranking(rows):
    """A feature ranking from (feature, n_levels, cramers_v, auc, iv) rows."""
    table = pd.DataFrame(rows, columns=["feature", "n_levels", "cramers_v", "auc", "iv"])
    return table.astype(
        {"n_levels": "int64", "cramers_v": "float64", "auc": "float64", "iv": "float64"}
    )


def rates_ranking():
    """RATES ranked against survived (top_n=2, n_buckets=3), worked by hand above."""
    ln2, ln3, ln4, ln5, ln7 = np.log(2), np.log(3), np.log(4), np.log(5), np.log(7)
    return pd.DataFrame(
        {
            "feature": ["fare", "deck", "sibsp", "alone"],
            "n_levels": [4, 4, 3, 2],
            "cramers_v": [(11 / 15) ** 0.5, (8 / 15) ** 0.5, 0.48**0.5, 0.6],
            "auc": [0.05, NAN, 0.26, NAN],
            "iv": [
                1.2 * ln7 + 0.2 * ln2 + 0.2 * ln3,
                0.6 * ln7 + 0.2 * ln2 + 0.4 * ln5,
                0.6 * ln4 + 0.6 * ln7,
                1.2 * ln4,
            ],
        }
    )


def rates_ranking_display():
    """RATES ranked against survived (top_n=2, n_buckets=3), as displayed: rounded to 3 decimals."""
    return pd.DataFrame(
        {
            "feature": ["fare", "deck", "sibsp", "alone"],
            "n_levels": [4, 4, 3, 2],
            "cramers_v": [0.856, 0.730, 0.693, 0.6],
            "auc": [0.05, NAN, 0.26, NAN],
            "iv": [2.693, 1.95, 1.999, 1.664],
        }
    )


# --- woe_table ---------------------------------------------------------------

# RATES against survived with top_n=2 and n_buckets=3, on the levels
# rates_table shows. 10 rows have a known target: 5 of the positive class and
# 5 of the other, so a level's pct_positive is n_positive / 5 * 100 and its
# pct_other is (n - n_positive) / 5 * 100.
#
# woe = ln(share of positive rows / share of other rows), with the shares as
# fractions, and iv_part = (share of positive rows - share of other rows) * woe.
# A level where both classes have rows uses its own counts:
# - deck C: 1 of 3 positive, 2 other. 0.2 and 0.4: woe ln(0.5) = -ln 2,
#   iv_part (0.2 - 0.4) * -ln 2 = 0.2 ln 2.
# - deck (missing): 1 and 1. 0.2 and 0.2: woe ln 1 = 0, iv_part 0.
# - fare (7.333, 12.667]: 2 and 1. 0.4 and 0.2: woe ln 2, iv_part 0.2 ln 2.
# - sibsp 0: 4 and 1. 0.8 and 0.2: woe ln 4, iv_part 0.6 ln 4.
# - sibsp 2: 1 and 1: woe 0, iv_part 0.
# - alone False: 1 and 4. 0.2 and 0.8: woe -ln 4, iv_part 0.6 ln 4.
# - alone True: 4 and 1: woe ln 4, iv_part 0.6 ln 4.
# A level where one class has no rows gets half a row added to both of its
# counts, for woe and iv_part only (the class totals stay 5 and 5):
# - deck B: 3 and 0, so 3.5 and 0.5. 0.7 and 0.1: woe ln 7, iv_part 0.6 ln 7.
# - deck (other): 0 and 2, so 0.5 and 2.5. 0.1 and 0.5: woe ln(0.2) = -ln 5,
#   iv_part (0.1 - 0.5) * -ln 5 = 0.4 ln 5.
# - fare (1.999, 7.333]: 3 and 0, as deck B: woe ln 7, iv_part 0.6 ln 7.
# - fare (12.667, 18.0]: 0 and 3, so 0.5 and 3.5. 0.1 and 0.7: woe -ln 7,
#   iv_part 0.6 ln 7.
# - fare (missing): 0 and 1, so 0.5 and 1.5. 0.1 and 0.3: woe -ln 3,
#   iv_part 0.2 ln 3.
# - sibsp 1: 0 and 3, as fare (12.667, 18.0]: woe -ln 7, iv_part 0.6 ln 7.
#
# The information value of each feature, the sum of its iv_part:
# - deck:  0.6 ln 7 + 0.2 ln 2 + 0.4 ln 5 = 1.1676 + 0.1386 + 0.6438 = 1.950
# - fare:  1.2 ln 7 + 0.2 ln 2 + 0.2 ln 3 = 2.3351 + 0.1386 + 0.2197 = 2.693
# - sibsp: 0.6 ln 4 + 0.6 ln 7 = 0.8318 + 1.1676 = 1.999
# - alone: 1.2 ln 4 = 1.664
LN2, LN3, LN4, LN5, LN7 = np.log(2), np.log(3), np.log(4), np.log(5), np.log(7)


def woe_rows(rows):
    """A weight of evidence table from (feature, level, n, n_positive, pct_positive, pct_other, woe, iv_part) rows."""
    columns = ["n", "n_positive", "pct_positive", "pct_other", "woe", "iv_part"]
    index = pd.MultiIndex.from_tuples([row[:2] for row in rows], names=["feature", "level"])
    table = pd.DataFrame([row[2:] for row in rows], index=index, columns=columns)
    types = {name: "int64" if name in ("n", "n_positive") else "float64" for name in columns}
    return table.astype(types)


def rates_woe():
    """The weight of evidence table of RATES with top_n=2 and n_buckets=3, worked by hand above."""
    return woe_rows(
        [
            ("deck", "B", 3, 3, 60.0, 0.0, LN7, 0.6 * LN7),
            ("deck", "C", 3, 1, 20.0, 40.0, -LN2, 0.2 * LN2),
            ("deck", "(other)", 2, 0, 0.0, 40.0, -LN5, 0.4 * LN5),
            ("deck", "(missing)", 2, 1, 20.0, 20.0, 0.0, 0.0),
            ("fare", "(1.999, 7.333]", 3, 3, 60.0, 0.0, LN7, 0.6 * LN7),
            ("fare", "(7.333, 12.667]", 3, 2, 40.0, 20.0, LN2, 0.2 * LN2),
            ("fare", "(12.667, 18.0]", 3, 0, 0.0, 60.0, -LN7, 0.6 * LN7),
            ("fare", "(missing)", 1, 0, 0.0, 20.0, -LN3, 0.2 * LN3),
            ("sibsp", "0", 5, 4, 80.0, 20.0, LN4, 0.6 * LN4),
            ("sibsp", "1", 3, 0, 0.0, 60.0, -LN7, 0.6 * LN7),
            ("sibsp", "2", 2, 1, 20.0, 20.0, 0.0, 0.0),
            ("alone", "False", 5, 1, 20.0, 80.0, -LN4, 0.6 * LN4),
            ("alone", "True", 5, 4, 80.0, 20.0, LN4, 0.6 * LN4),
        ]
    )


def rates_woe_display():
    """The weight of evidence table of RATES with top_n=2 and n_buckets=3, as displayed.

    feature and level move from the index into the first two columns, and
    the floats are rounded to 3 decimals: ln 7 = 1.946, ln 2 = 0.693,
    ln 5 = 1.609, ln 3 = 1.099, ln 4 = 1.386; 0.6 ln 7 = 1.168,
    0.2 ln 2 = 0.139, 0.4 ln 5 = 0.644, 0.2 ln 3 = 0.220, 0.6 ln 4 = 0.832.
    """
    return pd.DataFrame(
        {
            "feature": ["deck"] * 4 + ["fare"] * 4 + ["sibsp"] * 3 + ["alone"] * 2,
            "level": [
                "B",
                "C",
                "(other)",
                "(missing)",
                "(1.999, 7.333]",
                "(7.333, 12.667]",
                "(12.667, 18.0]",
                "(missing)",
                "0",
                "1",
                "2",
                "False",
                "True",
            ],
            "n": [3, 3, 2, 2, 3, 3, 3, 1, 5, 3, 2, 5, 5],
            "n_positive": [3, 1, 0, 1, 3, 2, 0, 0, 4, 0, 1, 1, 4],
            "pct_positive": [60.0, 20.0, 0.0, 20.0, 60.0, 40.0, 0.0, 0.0, 80.0, 0.0, 20.0, 20.0, 80.0],
            "pct_other": [0.0, 40.0, 40.0, 20.0, 0.0, 20.0, 60.0, 20.0, 20.0, 60.0, 20.0, 80.0, 20.0],
            "woe": [1.946, -0.693, -1.609, 0.0, 1.946, 0.693, -1.946, -1.099, 1.386, -1.946, 0.0, -1.386, 1.386],
            "iv_part": [1.168, 0.139, 0.644, 0.0, 1.168, 0.139, 1.168, 0.22, 0.832, 1.168, 0.0, 0.832, 0.832],
        }
    )


# --- target_summary ----------------------------------------------------------

# Eight customers whose target "churned" is 0 in five rows, 1 in two and
# missing in one (row 4). Every percent is of all 8 rows:
# - class 0:   rows 0 1 3 5 7, n 5, pct 5/8 = 62.5.
# - class 1:   rows 2 6,       n 2, pct 2/8 = 25.0.
# - (missing): row 4,          n 1, pct 1/8 = 12.5.
# Baseline: 2 rows of the positive class of the 7 with a known target,
# 2/7 = 0.2857..., printed as 0.286.
CLASSES = {
    "churned": [0, 0, 1, 0, None, 0, 1, 0],
    "plan": ["a", "b", "a", "a", "b", "b", "a", "a"],
}


def class_table(rows):
    """A target summary from (class, n, pct) rows, indexed by class."""
    table = pd.DataFrame(rows, columns=["class", "n", "pct"]).set_index("class")
    return table.astype({"n": "int64", "pct": "float64"})


def classes_summary():
    """The target summary of CLASSES, worked by hand above."""
    return class_table([("0", 5, 62.5), ("1", 2, 25.0), ("(missing)", 1, 12.5)])
