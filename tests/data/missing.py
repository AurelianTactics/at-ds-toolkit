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
