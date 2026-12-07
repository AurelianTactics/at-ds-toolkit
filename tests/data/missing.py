"""Hand-built data for the missing summary tests."""

import pandas as pd

NAN = float("nan")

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


def sentinels_display():
    """The missing summary of SENTINELS with na_values=[-999, ""], as displayed.

    The column names move from the index into a ``column`` column, and
    pct_missing is rounded to 3 decimals: 3 of 6 rows is 50.0, 2 of 6 rows
    is 33.333.
    """
    return pd.DataFrame(
        {
            "column": ["score", "code", "label"],
            "n_missing": [3, 2, 2],
            "pct_missing": [50.0, 33.333, 33.333],
        }
    )


# Six rows with columns missing in the same rows, or in opposite rows.
# 1 marks a missing value, counting na_values=[-999] as missing:
#
#   row    region  income  score  note
#   0      1       1       0      1
#   1      1       1       0      0
#   2      0       0       1      1
#   3      0       0       1      0
#   4      0       0       1      0
#   5      0       0       0      0
#
# "id" and "flag" have nothing missing and "gone" is all missing, so all
# three are left out. "income" is missing only through its -999 sentinel.
# "score" mixes NaN and null, which both count as missing.
#
# For two 0/1 columns the Pearson correlation is
# (n * n_both - n_a * n_b) / sqrt(n_a * (n - n_a) * n_b * (n - n_b)),
# with n = 6 rows and n_a, n_b each column's missing count:
# - region, income: n_both 2, (12 - 4) / sqrt(2*4*2*4) = 8 / 8 = 1.
# - region, score:  n_both 0, (0 - 6) / sqrt(2*4*3*3) = -6 / sqrt(72) = -1/sqrt(2).
# - region, note:   n_both 1, (6 - 4) / sqrt(2*4*2*4) = 2 / 8 = 0.25.
# - income's pairs are the same as region's: they are missing in the same rows.
# - score, note:    n_both 1, (6 - 6) / sqrt(3*3*2*4) = 0.
TOGETHER = {
    "id": [1, 2, 3, 4, 5, 6],
    "region": [None, None, "north", "south", "east", "west"],
    "income": [-999, -999, 10, 20, 30, 40],
    "score": [1.0, 2.0, NAN, None, NAN, 3.0],
    "note": [None, "b", None, "d", "e", "f"],
    "flag": [True, False, True, True, False, False],
    "gone": [None, None, None, None, None, None],
}

HALF_ROOT = 2**-0.5


def together_table(rows):
    """Build a top_missing_together table from (column_a, column_b, correlation, n_both_missing) rows."""
    return pd.DataFrame(
        {
            "column_a": pd.Series([row[0] for row in rows], dtype="object"),
            "column_b": pd.Series([row[1] for row in rows], dtype="object"),
            "correlation": pd.Series([row[2] for row in rows], dtype="float64"),
            "n_both_missing": pd.Series([row[3] for row in rows], dtype="int64"),
        }
    )


def together_with_sentinels():
    """Every pair of TOGETHER with na_values=[-999], strongest first, ties in dataset order."""
    return together_table(
        [
            ("region", "income", 1.0, 2),
            ("region", "score", -HALF_ROOT, 0),
            ("income", "score", -HALF_ROOT, 0),
            ("region", "note", 0.25, 1),
            ("income", "note", 0.25, 1),
            ("score", "note", 0.0, 1),
        ]
    )


def together_without_sentinels():
    """Every pair of TOGETHER without na_values: income has nothing missing and is left out."""
    return together_table(
        [
            ("region", "score", -HALF_ROOT, 0),
            ("region", "note", 0.25, 1),
            ("score", "note", 0.0, 1),
        ]
    )
