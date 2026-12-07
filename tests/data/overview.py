"""Hand-built data for the overview tests, also used by other topics as a general frame.

The empty and single-row frames in conftest.py are cut from PEOPLE.
"""

import pandas as pd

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

# --- duplicate_keys ----------------------------------------------------------

# Twelve orders. The key is "customer", or "customer" and "day" together.
# - "customer" is missing on rows 5 and 10.
# - "day" is missing on row 6, so pandas stores it as floats (1.0, 2.0, ...).
ORDERS = {
    "customer": ["c3", "c1", "c2", "c1", "c3", None, "c4", "c1", "c3", "c5", None, "c2"],
    "day": [1, 1, 2, 1, 2, 1, None, 2, 2, 1, 3, 2],
    "amount": [5.0, 7.5, 3.0, 7.5, 2.0, 4.0, 9.0, 1.0, 6.0, 8.0, 2.5, 3.0],
}


def orders_by_customer():
    """The duplicate keys of ORDERS keyed by "customer", worked by hand.

    Rows 5 and 10 are left out (2 rows). Of the other 10: c1 3 times, c3 3
    times, c2 twice, c4 and c5 once. So 8 rows share a key, in 3 duplicate
    keys. c1 and c3 tie at 3 rows; "c1" sorts first.
    """
    return pd.DataFrame({"customer": ["c1", "c3", "c2"], "n_rows": [3, 3, 2]})


def orders_by_customer_and_day():
    """The duplicate keys of ORDERS keyed by "customer" and "day", worked by hand.

    Rows 5 and 10 (no customer) and 6 (no day) are left out (3 rows). Of the
    other 9: (c1, 1) twice, (c2, 2) twice, (c3, 2) twice; (c1, 2), (c3, 1)
    and (c5, 1) once. So 6 rows share a key, in 3 duplicate keys, all tied
    at 2 rows: c1, c2, c3 by text. day is stored as floats.
    """
    return pd.DataFrame(
        {"customer": ["c1", "c2", "c3"], "day": [1.0, 2.0, 2.0], "n_rows": [2, 2, 2]}
    )


# A numeric key whose order as text differs from its order as numbers:
# 9, 10 and 2 each appear twice, 7 once. As text "10" < "2" < "9".
CODES = {"code": [9, 10, 2, 9, 10, 7, 2]}
