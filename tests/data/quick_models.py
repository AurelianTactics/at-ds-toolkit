"""Hand-built data for the quick models tests, with expected values."""

from datetime import datetime

import numpy as np
import pandas as pd

NAN = float("nan")

# --- best_single_splits ------------------------------------------------------

# Eleven customers with the target "churned" (missing in row 10, which is
# left out). The depth-1 tree picks the cut with the lowest weighted Gini
# impurity, 2 p (1 - p) on each side weighted by the side's share of rows.
# Thresholds are midpoints of whole numbers, so they are exact.
#
# - "tenure" (no missing values): rows 0-9 hold 1 to 10, churned
#   1 1 1 0 1 0 0 0 0 0 (4 of 10). Cut at 3.5: 3 rows all 1 (Gini 0) and 7
#   rows with one 1 (Gini 2 (1/7)(6/7) = 12/49), weighted 0.7 * 12/49 = 0.171.
#   Cut at 4.5: 4 rows with three 1s (0.375) and 6 with one (0.278),
#   weighted 0.15 + 0.167 = 0.317. Cut at 5.5: 5 rows with four 1s
#   (2 * 0.8 * 0.2 = 0.32) and 5 rows all 0 (0), weighted 0.16, the lowest.
#   Below 5.5: n 5, rate 0.8. Above: n 5, rate 0. rate_gap 0.8. n_missing 0.
# - "calls" (missing in rows 3 and 9): rows 0 1 2 4 5 6 7 8 hold
#   6 5 4 3 2 1 2 1, churned 1 1 1 1 0 0 0 0. Cut at 2.5 (between 2 and 3)
#   separates the classes: below n 4, rate 0; above n 4, rate 1; rate_gap 1.
#   n_missing 2 (row 10's missing target does not count).
# - "flat" holds one value, so cannot be split: missing everywhere but
#   feature and n_missing (0), and last.
# - "plan" (text), "paperless" (boolean, so categorical) and "joined"
#   (datetime) are not numeric features.
#
# Sharpest first: calls (1.0), tenure (0.8), then flat.
SPLITS = {
    "churned": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, None],
    "tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1],
    "calls": [6, 5, 4, None, 3, 2, 1, 2, 1, None, 9],
    "flat": [7] * 11,
    "plan": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a"],
    "paperless": [True, False] * 5 + [True],
    "joined": [datetime(2024, 1, 1)] * 11,
}

# Twenty rows of "x" (1 to 20) whose only churned row is x = 1.
# - With at least 5% (1 row) on each side, the cut at 1.5 separates the
#   classes: below n 1, rate 1; above n 19, rate 0; rate_gap 1.
# - With at least 25% (5 rows) on each side, the cut is at k.5 with k from
#   5 to 15 rows below, holding the churned row: weighted Gini
#   (k / 20) * 2 (1/k)(1 - 1/k) = (k - 1) / (10 k), lowest at k = 5 (0.08).
#   Below 5.5: n 5, rate 0.2. Above: n 15, rate 0. rate_gap 0.2.
# - With at least 60% on each side, no cut is possible.
SLIVER = {
    "churned": [1] + [0] * 19,
    "x": list(range(1, 21)),
}


# Sixty-one copies of SLIVER's "x", x00 to x60: a best single splits table
# longer than pandas' 60 rows, to check that a table is shown whole. Each
# copy splits as "x" does with 5% on each side, and the ties come in column
# order.
MANY_SLIVERS = {"churned": SLIVER["churned"], **{f"x{i:02d}": SLIVER["x"] for i in range(61)}}


def many_slivers_splits():
    """MANY_SLIVERS split against churned: one row per copy, as SLIVER's "x" (worked above)."""
    return splits_table([(f"x{i:02d}", 1.5, 1, 1.0, 19, 0.0, 1.0, 0) for i in range(61)])


def splits_table(rows):
    """A best single splits table from (feature, threshold, n_below,
    target_rate_below, n_above, target_rate_above, rate_gap, n_missing) rows."""
    table = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "threshold",
            "n_below",
            "target_rate_below",
            "n_above",
            "target_rate_above",
            "rate_gap",
            "n_missing",
        ],
    )
    return table.astype(
        {
            "threshold": "float64",
            "n_below": "Int64",
            "target_rate_below": "float64",
            "n_above": "Int64",
            "target_rate_above": "float64",
            "rate_gap": "float64",
            "n_missing": "int64",
        }
    )


def splits_worked_by_hand():
    """SPLITS split against churned, worked by hand above."""
    return splits_table(
        [
            ("calls", 2.5, 4, 0.0, 4, 1.0, 1.0, 2),
            ("tenure", 5.5, 5, 0.8, 5, 0.0, 0.8, 0),
            ("flat", NAN, NAN, NAN, NAN, NAN, NAN, 0),
        ]
    )


# --- quick_importance --------------------------------------------------------


def planted(n_rows=600, seed=0):
    """Customers whose "churned" follows one planted feature, "calls", and nothing else.

    churned is 1 when calls plus noise passes 0.5, so calls predicts it
    well but not perfectly. "tenure" and "spend" are numeric noise, "plan"
    is categorical noise with 15 levels (so some become "(other)") and
    missing in about 1 row in 10, and "joined" is a date, which is never a
    feature. Drawn from a seeded generator: a forest's numbers cannot be
    worked out by hand, so the tests check what must hold.
    """
    rng = np.random.default_rng(seed)
    calls = rng.normal(size=n_rows)
    churned = (calls + rng.normal(scale=0.8, size=n_rows) > 0.5).astype(int)
    plan = rng.choice([f"plan_{i:02d}" for i in range(15)], size=n_rows).astype(object)
    plan[rng.random(n_rows) < 0.1] = None
    return {
        "churned": churned,
        "tenure": rng.normal(size=n_rows),
        "calls": calls,
        "plan": plan,
        "spend": rng.uniform(size=n_rows),
        "joined": [datetime(2024, 1, 1)] * n_rows,
    }


def planted_flag():
    """planted() as a DataFrame, with "plan" an object column of 1, True and 1.0, and churned 1 where it is True.

    Python takes 1, True and 1.0 as equal, so plan says everything about
    churned only when its three values are three levels. calls is now noise.
    """
    flag = pd.Series([1, True, 1.0] * 200, dtype="object")
    return pd.DataFrame(planted()).assign(plan=flag, churned=(flag.map(type) == bool).astype(int))


# --- top_feature_pairs -------------------------------------------------------


def planted_pair(n_rows=1_000, seed=0):
    """A seeded frame whose target is predicted by a pair of features only together.

    "churned" is 1 when "colour" is red or "size" is over 5, but not both
    (an exclusive or), with about 1 row in 10 flipped. Alone, each of the
    two says almost nothing: in each colour, and on each side of 5, about
    half the rows churned. "noise" (numeric) and "shape" (text, three
    levels) are drawn apart from the target. "joined" is a date, so never
    a feature.
    """
    rng = np.random.default_rng(seed)
    colour = rng.choice(["red", "blue"], size=n_rows)
    size = rng.uniform(0, 10, size=n_rows)
    churned = (colour == "red") ^ (size > 5) ^ (rng.random(n_rows) < 0.1)
    return {
        "noise": rng.normal(size=n_rows),
        "colour": colour,
        "shape": rng.choice(["circle", "square", "star"], size=n_rows),
        "size": size,
        "joined": [datetime(2024, 1, 1)] * n_rows,
        "churned": churned.astype(int),
    }
