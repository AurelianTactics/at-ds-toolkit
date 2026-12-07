"""Hand-built data for the text function tests, with expected values."""

import pandas as pd

NAN = float("nan")

# --- text_length_summary -----------------------------------------------------

# Five rows with one column per case to check. Words are the pieces between
# spaces, so several spaces in a row, and spaces at the ends, add no words.
# - "note": "late delivery" twice (13 characters, 2 words), "great  service
#   here" with two spaces in a row (19 characters, 3 words), the empty
#   string "" (0 characters, 0 words) and one missing value. So n 4,
#   n_unique 3; characters 0, 13, 13, 19 and words 0, 2, 2, 3.
# - "tag": "a b c" (5 characters, 3 words), " x " with spaces at both ends
#   (3 characters, 1 word), "yy" (2 characters, 1 word) and two missing
#   values. So n 3, n_unique 3; characters 2, 3, 5 and words 1, 1, 3.
# - "reply": missing in every row, so n 0 and no statistics.
# - "score": integers, not strings, so it is not a text column.
NOTES = {
    "note": ["late delivery", "great  service here", None, "late delivery", ""],
    "tag": ["a b c", " x ", None, None, "yy"],
    "reply": [None] * 5,
    "score": [1, 2, 3, 4, 5],
}

LENGTH_COLUMNS = [
    "n",
    "n_unique",
    "chars_min",
    "chars_median",
    "chars_mean",
    "chars_max",
    "words_min",
    "words_median",
    "words_mean",
    "words_max",
]


def length_table(rows):
    """Build a text_length_summary table from {column name: [n, n_unique, chars_min, ...]}, with its dtypes."""
    table = pd.DataFrame.from_dict(rows, orient="index", columns=LENGTH_COLUMNS)
    statistics = {name: "float64" for name in LENGTH_COLUMNS[2:]}
    return table.astype({"n": "int64", "n_unique": "int64", **statistics})


def notes_lengths():
    """The text length summary of NOTES' "note", "tag" and "reply", worked by hand above.

    - "note": characters 0, 13, 13, 19: median 13, mean 45 / 4 = 11.25.
      Words 0, 2, 2, 3: median 2, mean 7 / 4 = 1.75.
    - "tag": characters 2, 3, 5: median 3, mean 10 / 3. Words 1, 1, 3:
      median 1, mean 5 / 3.
    - "reply": n 0, n_unique 0, every statistic missing.
    """
    return length_table(
        {
            "note": [4, 3, 0, 13, 11.25, 19, 0, 2, 1.75, 3],
            "tag": [3, 3, 2, 3, 10 / 3, 5, 1, 1, 5 / 3, 3],
            "reply": [0, 0, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],
        }
    )


def notes_lengths_display():
    """The text length summary of NOTES' "note", "tag" and "reply" as displayed.

    The column names move from the index into a ``column`` column, and
    floats are rounded to 3 decimals: 10 / 3 shows as 3.333 and 5 / 3 as 1.667.
    """
    return pd.DataFrame(
        {
            "column": ["note", "tag", "reply"],
            "n": [4, 3, 0],
            "n_unique": [3, 3, 0],
            "chars_min": [0.0, 2.0, NAN],
            "chars_median": [13.0, 3.0, NAN],
            "chars_mean": [11.25, 3.333, NAN],
            "chars_max": [19.0, 5.0, NAN],
            "words_min": [0.0, 1.0, NAN],
            "words_median": [2.0, 1.0, NAN],
            "words_mean": [1.75, 1.667, NAN],
            "words_max": [3.0, 3.0, NAN],
        }
    )
