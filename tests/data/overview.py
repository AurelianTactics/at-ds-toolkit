"""Hand-built data for the overview tests, also used by other topics as a general frame.

The empty and single-row frames in conftest.py are cut from PEOPLE.
"""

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
