"""Hand-built data for the findings tests, one frame per check.

Each frame plants a case the check must find and a near miss it must not,
and is built so that no other check finds anything in it, unless said.
"""

import pandas as pd


def findings_table(rows):
    """Build a findings table from (column, check, detail) rows, with its dtypes and a plain 0..n index."""
    return pd.DataFrame(rows, columns=["column", "check", "detail"], dtype="object")


# --- constant ----------------------------------------------------------------

# Ten rows.
# - "country": "US" in 8 rows, missing in 2. One distinct non-missing value,
#   so constant: 8 of 10 rows, 80.0%.
# - "currency": "USD" in 9 rows, "usd" in 1. Two distinct values: a near miss.
# - "version": 2 in every row. Constant: 10 of 10 rows, 100.0%.
CONSTANT = {
    "country": ["US"] * 8 + [None] * 2,
    "currency": ["USD"] * 9 + ["usd"],
    "version": [2] * 10,
}


def constant_found():
    """The findings of CONSTANT, worked by hand above."""
    return findings_table(
        [
            ("country", "constant", "only value 'US', in 8 of 10 rows (80.0%)"),
            ("version", "constant", "only value 2, in 10 of 10 rows (100.0%)"),
        ]
    )


# --- near constant -----------------------------------------------------------

# A hundred rows.
# - "plan": "basic" in 99 rows, "pro" in 1. Its most frequent value fills
#   99.0% of the rows: near constant at the default near_constant_pct=99.
# - "region": "north" in 98 rows, "south" in 2: 98.0%, a near miss (found
#   with near_constant_pct=98).
# - "is_test" (boolean): False in 99 rows, True in 1: near constant.
# - "score": 1.5 in 99 rows, missing in 1. Constant, so not near constant
#   as well, though 1.5 fills 99.0% of the rows.
# The constant finding comes first, then the near constant ones, in column order.
NEAR_CONSTANT = {
    "plan": ["basic"] * 99 + ["pro"],
    "region": ["north"] * 98 + ["south"] * 2,
    "is_test": [False] * 99 + [True],
    "score": [1.5] * 99 + [None],
}


def near_constant_found():
    """The findings of NEAR_CONSTANT, worked by hand above."""
    return findings_table(
        [
            ("score", "constant", "only value 1.5, in 99 of 100 rows (99.0%)"),
            ("plan", "near constant", "most frequent value 'basic', in 99 of 100 rows (99.0%)"),
            ("is_test", "near constant", "most frequent value False, in 99 of 100 rows (99.0%)"),
        ]
    )
