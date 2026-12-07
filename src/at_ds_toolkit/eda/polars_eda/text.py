"""Text column summaries of a polars DataFrame, returned as pandas DataFrames.

A text column is one the caller names: every function here takes the names
in ``columns`` and checks them with _check_text_columns.

These functions show words from the raw text, so PII written inside a text
column (a name or an email in a note) will be shown. ``screen_pii`` masks
or clears whole values only; it does not look inside them.
"""

import pandas as pd
import polars as pl
from IPython.display import display

from ._helpers import _check_columns_exist, _display_form, _n_missing


def text_length_summary(df: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Display and return how long each text column's values are, in characters and in words.

    ``columns`` names the text columns. Each must hold strings; a column
    that is not in df, or holds anything else, raises a ValueError naming it.

    Warning: text functions show words from the raw text, so PII written
    inside a text column will be shown. ``screen_pii`` masks whole values
    only.

    One row per text column, in the order given, indexed by column name.
    Missing values are ignored:

    - ``n``: the number of non-missing values
    - ``n_unique``: the number of distinct non-missing values
    - ``chars_min``, ``chars_median``, ``chars_mean``, ``chars_max``: the
      number of characters in each value
    - ``words_min``, ``words_median``, ``words_mean``, ``words_max``: the
      number of words in each value. Words are the pieces between spaces
      (or tabs or line breaks), so several spaces in a row, or spaces at
      the ends, add no words; the empty string has 0 words.

    A text column with no values (all missing, or no rows) has ``n`` 0 and
    missing statistics.

    Plain polars on all rows. Displays the table with its index as columns
    (a ``column`` column), rounded to 3 decimals; returns it as a pandas
    DataFrame, indexed, at full precision.
    """
    _check_text_columns(df, columns)
    rows = {}
    for name in columns:
        values = df[name].drop_nulls()
        if values.dtype != pl.String:
            # A column that passed the check but is not a String column has no values.
            values = pl.Series(name, [], dtype=pl.String)
        chars = values.str.len_chars()
        words = values.str.count_matches(r"\S+")
        rows[name] = [
            values.len(),
            values.n_unique(),
            chars.min(),
            chars.median(),
            chars.mean(),
            chars.max(),
            words.min(),
            words.median(),
            words.mean(),
            words.max(),
        ]
    statistics = [
        "chars_min",
        "chars_median",
        "chars_mean",
        "chars_max",
        "words_min",
        "words_median",
        "words_mean",
        "words_max",
    ]
    summary = pd.DataFrame.from_dict(rows, orient="index", columns=["n", "n_unique"] + statistics)
    summary = summary.astype({"n": "int64", "n_unique": "int64", **{name: "float64" for name in statistics}})
    display(_display_form(summary))
    return summary


def _check_text_columns(df: pl.DataFrame, columns: list[str]) -> None:
    """Raise a ValueError naming the first of columns that is not in df or does not hold strings.

    Every text function calls this on its ``columns``. A column holds
    strings when it is a String column. A column with no values (all
    missing, or no rows) passes, whatever its dtype, as in pandas.
    """
    _check_columns_exist(df, columns)
    for name in columns:
        column = df[name]
        if column.dtype != pl.String and _n_missing(column) < column.len():
            raise ValueError(f"Column {name!r} is not a text column: it does not hold strings.")
