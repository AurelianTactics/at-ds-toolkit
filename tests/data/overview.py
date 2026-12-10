"""Hand-built data for the overview tests, also used by other topics as a general frame.

The empty and single-row frames, empty and single_row, are cut from PEOPLE.
"""

from datetime import date

import pandas as pd
import polars as pl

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


# More columns than the 100 pandas' info() lists one by one: 101 columns,
# c000 to c100, each with 3 rows and one missing value, so 2 non-missing.
WIDE = {f"c{i:03d}": [i, None, i] for i in range(101)}


def empty(library):
    """The people columns with no rows, for library ("pandas" or "polars")."""
    if library == "pandas":
        return pd.DataFrame(PEOPLE).head(0)
    return pl.DataFrame(PEOPLE).head(0)


def single_row(library):
    """The first person only, for library ("pandas" or "polars")."""
    if library == "pandas":
        return pd.DataFrame(PEOPLE).head(1)
    return pl.DataFrame(PEOPLE).head(1)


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
    return pd.DataFrame({"customer": ["c1", "c2", "c3"], "day": [1.0, 2.0, 2.0], "n_rows": [2, 2, 2]})


# A numeric key whose order as text differs from its order as numbers:
# 9, 10 and 2 each appear twice, 7 once. As text "10" < "2" < "9".
CODES = {"code": [9, 10, 2, 9, 10, 7, 2]}


# --- guess_column_kinds ------------------------------------------------------

# Twenty orders, one column per kind and a column on each side of each
# threshold (min_words=8, min_distinct_pct=95, so a key needs 19 distinct
# values in its 20 rows). "joined" becomes a date column in kinds_frame below.
EIGHT_WORDS = "the parcel came late and the box tore"  # 8 words
SEVEN_WORDS = "the parcel came late and box tore"  # 7 words
KINDS = {
    # 19 distinct strings in 20 rows: 95% -> key.
    "customer": [f"c{i:02d}" for i in range(19)] + ["c00"],
    # 18 distinct strings in 20 rows: 90% -> categorical.
    "shop": [f"s{i:02d}" for i in range(18)] + ["s00", "s01"],
    # 19 distinct integers in 20 rows: 95% -> key.
    "order": list(range(1, 20)) + [1],
    # 18 distinct integers in 20 rows: 90% -> numeric.
    "store": list(range(1, 19)) + [1, 2],
    # 20 distinct floats: a float column is never a key -> numeric.
    "price": [i + 0.5 for i in range(20)],
    # 20 distinct dates -> date (a date column is never a key).
    "joined": [date(2024, 1, 1 + i) for i in range(20)],
    # 20 distinct notes of 9 words each ("order", its number, then 7 more):
    # average 9.0 -> text, not key, since the text rule comes first.
    "note": [f"order {i} arrived late and the box was torn" for i in range(20)],
    # 8 words and 7 words in turn: average 7.5 -> categorical.
    "remark": [EIGHT_WORDS, SEVEN_WORDS] * 10,
    # 19 notes of 8 words and one missing value: the average of the
    # non-missing values is 8.0 -> text. (Counting the missing value as
    # 0 words would give 7.6.)
    "summary": [EIGHT_WORDS] * 19 + [None],
    # Booleans -> categorical.
    "paid": [True, False] * 10,
    # Every value missing -> categorical.
    "blank": [None] * 20,
}


def kinds_frame(library):
    """KINDS for library ("pandas" or "polars").

    pandas has no date dtype, so "joined" is pandas datetimes at midnight;
    polars gets "joined" as a Date column and "blank" of polars' Null dtype.
    """
    if library == "pandas":
        return pd.DataFrame(KINDS).astype({"joined": "datetime64[ns]"})
    return pl.DataFrame(KINDS)


def kinds_guessed():
    """The kinds of KINDS with the default thresholds, worked by hand above."""
    rows = {
        "customer": ("key", "distinct values number 95.0% of rows"),
        "shop": ("categorical", "no other kind fits"),
        "order": ("key", "distinct values number 95.0% of rows"),
        "store": ("numeric", "integer or float dtype"),
        "price": ("numeric", "integer or float dtype"),
        "joined": ("date", "date dtype"),
        "note": ("text", "values average 9.0 words"),
        "remark": ("categorical", "no other kind fits"),
        "summary": ("text", "values average 8.0 words"),
        "paid": ("categorical", "no other kind fits"),
        "blank": ("categorical", "no other kind fits"),
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["kind", "reason"])


# Words are the pieces between spaces: runs of spaces, and spaces at the
# ends, make no empty words. 4 words and 8 words: average 6.0.
SPACED = {"note": ["  one  two   three four  ", "five six seven eight nine ten eleven twelve"]}

# An integer key with one missing value: pandas stores it as floats, so it
# is numeric, not a key, though 19 of its 20 rows hold distinct values.
KEY_WITH_A_GAP = {"order": list(range(1, 20)) + [None]}


# --- settings_from_guess -----------------------------------------------------


def kinds_table(kinds: dict[str, str]) -> pd.DataFrame:
    """A kinds table as guess_column_kinds returns it: kind and reason, indexed by column name.

    The reasons are made up: settings_from_guess reads only the kinds.
    """
    return pd.DataFrame({"kind": list(kinds.values()), "reason": "made up"}, index=list(kinds))


# One column of each kind: a key, a text column and a date column, then a
# numeric and a categorical column that no setting is guessed from.
ONE_OF_EACH = {"customer": "key", "note": "text", "joined": "date", "price": "numeric", "shop": "categorical"}

# Each case: (id, kinds, settings, expected text columns, keys and date
# columns, expected printed lines), worked out by hand.
SETTINGS_CASES = [
    (
        "every setting guessed",
        ONE_OF_EACH,
        {},
        (["note"], [["customer"]], ["joined"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: ['joined'] (guessed)",
        ],
    ),
    (
        "every setting named",
        ONE_OF_EACH,
        {"text_columns": ["shop"], "key_columns": ["price"], "date_columns": ["joined"]},
        (["shop"], [["price"]], ["joined"]),
        [
            "Text columns: ['shop'] (named)",
            "Key columns: ['price'] (named, one key)",
            "Date columns: ['joined'] (named)",
        ],
    ),
    (
        "empty lists of text columns and key columns",
        ONE_OF_EACH,
        {"text_columns": [], "key_columns": []},
        ([], [], ["joined"]),
        [
            "Text columns: [] (named)",
            "Key columns: [] (named, one key)",
            "Date columns: ['joined'] (guessed)",
        ],
    ),
    (
        "a named key of two columns",
        ONE_OF_EACH,
        {"key_columns": ["customer", "joined"]},
        (["note"], [["customer", "joined"]], ["joined"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer', 'joined'] (named, one key)",
            "Date columns: ['joined'] (guessed)",
        ],
    ),
    (
        "two guessed keys",
        {"customer": "key", "order": "key", "note": "text", "joined": "date"},
        {},
        (["note"], [["customer"], ["order"]], ["joined"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer', 'order'] (guessed, each a key on its own)",
            "Date columns: ['joined'] (guessed)",
        ],
    ),
    (
        "two guessed date columns",
        {"customer": "key", "shipped": "date", "note": "text", "joined": "date"},
        {},
        # Every date column, in column order, on one line.
        (["note"], [["customer"]], ["shipped", "joined"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: ['shipped', 'joined'] (guessed)",
        ],
    ),
    (
        "one of two guessed date columns named",
        {"customer": "key", "shipped": "date", "note": "text", "joined": "date"},
        {"date_columns": ["joined"]},
        (["note"], [["customer"]], ["joined"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: ['joined'] (named)",
        ],
    ),
    (
        "named date columns kept in the order given",
        {"customer": "key", "shipped": "date", "note": "text", "joined": "date"},
        {"date_columns": ["joined", "shipped"]},
        (["note"], [["customer"]], ["joined", "shipped"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: ['joined', 'shipped'] (named)",
        ],
    ),
    (
        "an empty list of date columns",
        # The guessed date column is overruled: no date columns.
        ONE_OF_EACH,
        {"date_columns": []},
        (["note"], [["customer"]], []),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: [] (named)",
        ],
    ),
    (
        "no guessed date column",
        {"customer": "key", "note": "text", "price": "numeric"},
        {},
        (["note"], [["customer"]], []),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: [] (guessed)",
        ],
    ),
    (
        "a named date column that is not a guessed one",
        ONE_OF_EACH,
        # "renewed" is not in the kinds table: no column is checked against the data.
        {"date_columns": ["renewed"]},
        (["note"], [["customer"]], ["renewed"]),
        [
            "Text columns: ['note'] (guessed)",
            "Key columns: ['customer'] (guessed, each a key on its own)",
            "Date columns: ['renewed'] (named)",
        ],
    ),
    (
        "an empty kinds table",
        # A dataset with no columns: nothing is guessed, so there is no setting to fill.
        {},
        {},
        ([], [], []),
        [
            "Text columns: [] (guessed)",
            "Key columns: [] (guessed, each a key on its own)",
            "Date columns: [] (guessed)",
        ],
    ),
]


# --- quick_models_data -------------------------------------------------------

# Six customers: a key of one column (customer) and a key of two (order and
# line), two date columns, a masked PII column (email), and the features
# the quick models run on. "joined" and "shipped" become date columns in
# models_data below. "renewed" holds dates written as text, so it is not guessed
# a date column; it is named as a date column in two cases.
MODELS_DATA = {
    "customer": [1, 2, 3, 4, 5, 6],
    "order": [10, 10, 11, 11, 12, 12],
    "line": [1, 2, 1, 2, 1, 2],
    "joined": [date(2024, 1, day) for day in range(1, 7)],
    "shipped": [date(2024, 2, day) for day in range(1, 7)],
    "renewed": ["2025-01", "2025-02", "2025-01", "2025-03", "2025-02", "2025-01"],
    "email": ["#1", "#2", "#3", "#4", "#5", "#6"],
    "price": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
    "shop": ["a", "b", "a", "b", "a", "b"],
    "churned": [0, 1, 0, 1, 1, 0],
}


def models_data(library):
    """MODELS_DATA for library ("pandas" or "polars").

    pandas has no date dtype, so "joined" and "shipped" are pandas datetimes
    at midnight; polars gets them as Date columns.
    """
    if library == "pandas":
        return pd.DataFrame(MODELS_DATA).astype({"joined": "datetime64[ns]", "shipped": "datetime64[ns]"})
    return pl.DataFrame(MODELS_DATA)


# The kinds of MODELS_DATA's columns, as guess_column_kinds might give them
# on the dataset before its text column was dropped: "note" is that text
# column, and "sent" a date column also gone from MODELS_DATA, so neither is
# in the dataset passed to quick_models_data.
MODELS_DATA_KINDS = {
    "customer": "key",
    "order": "numeric",
    "line": "numeric",
    "joined": "date",
    "shipped": "date",
    "renewed": "categorical",
    "email": "categorical",
    "price": "numeric",
    "shop": "categorical",
    "churned": "numeric",
    "note": "text",
    "sent": "date",
}

# Each case: (id, arguments after df and kinds, the columns kept), worked
# out by hand. The guessed date columns, joined and shipped, are left out in
# every case.
MODELS_DATA_CASES = [
    (
        "the keys left out",
        {"keys": [["customer"], ["order", "line"]], "date_columns": ["joined"], "pii_columns": []},
        ["renewed", "email", "price", "shop", "churned"],
    ),
    (
        "every guessed date column left out",
        {"keys": [], "date_columns": ["joined"], "pii_columns": []},
        ["customer", "order", "line", "renewed", "email", "price", "shop", "churned"],
    ),
    (
        "no date columns in the settings",
        {"keys": [], "date_columns": [], "pii_columns": []},
        ["customer", "order", "line", "renewed", "email", "price", "shop", "churned"],
    ),
    (
        "a named date column that is not a guessed one left out",
        {"keys": [], "date_columns": ["renewed"], "pii_columns": []},
        ["customer", "order", "line", "email", "price", "shop", "churned"],
    ),
    (
        "every named date column left out",
        {"keys": [], "date_columns": ["shipped", "renewed", "price"], "pii_columns": []},
        ["customer", "order", "line", "email", "shop", "churned"],
    ),
    (
        "the PII columns kept by default",
        {"keys": [["customer"]], "date_columns": ["joined"], "pii_columns": ["email"]},
        ["order", "line", "renewed", "email", "price", "shop", "churned"],
    ),
    (
        "the PII columns left out with drop_pii",
        {"keys": [["customer"]], "date_columns": ["joined"], "pii_columns": ["email"], "drop_pii": True},
        ["order", "line", "renewed", "price", "shop", "churned"],
    ),
    (
        "columns to leave out that the dataset does not hold passed over",
        # "gone", "also_gone" and "phone" are in neither the dataset nor
        # the kinds; "sent" is a date column in the kinds only.
        {"keys": [["gone"]], "date_columns": ["also_gone"], "pii_columns": ["email", "phone"], "drop_pii": True},
        ["customer", "order", "line", "renewed", "price", "shop", "churned"],
    ),
]


# --- downcast ----------------------------------------------------------------

# Ten rows, one column per rule of downcast (max_distinct_pct=50, so a
# string column needs at most half as many distinct values as non-missing
# rows). "joined" becomes a date column and "small" an 8-bit integer
# column in downcast_frame below.
DOWNCAST = {
    # The smallest and largest 32-bit integers, and values between: fits.
    "fits": [-(2**31), 2**31 - 1, 0, 1, 2, 3, 4, 5, 6, 7],
    # One value one past the largest 32-bit integer: does not fit.
    "too_big": [2**31, 0, 1, 2, 3, 4, 5, 6, 7, 8],
    # An integer column with a missing value: floats in pandas, so left
    # alone; integers with a null in polars, which fit.
    "with_gap": [1, 2, 3, 4, 5, 6, 7, 8, 9, None],
    # 5 distinct strings in 10 rows: 50% -> category.
    "plan": ["a", "b", "c", "d", "e"] * 2,
    # 6 distinct strings in 10 rows: 60% -> left alone.
    "city": ["p", "q", "r", "s", "t", "u", "p", "q", "r", "s"],
    # 4 distinct strings in 6 non-missing rows: 67% -> left alone, though
    # they are only 40% of all 10 rows.
    "colour": ["red", "blue", "green", "grey", "red", "blue", None, None, None, None],
    # Floats, booleans and dates with few distinct values: left alone.
    "price": [1.5, 2.5] * 5,
    "paid": [True, False] * 5,
    "joined": [date(2024, 1, 1), date(2024, 1, 2)] * 5,
    # Small integers, already narrower than 64 bits: left alone.
    "small": [1, 2] * 5,
    # Every value missing: no strings, so left alone.
    "blank": [None] * 10,
}


def downcast_frame(library):
    """DOWNCAST for library ("pandas" or "polars").

    In pandas "joined" is pandas datetimes at midnight and "small" 8-bit
    integers; in polars "joined" is a Date column, "small" Int8 and "blank"
    of polars' Null dtype.
    """
    if library == "pandas":
        return pd.DataFrame(DOWNCAST).astype({"joined": "datetime64[ns]", "small": "int8"})
    return pl.DataFrame(DOWNCAST, schema_overrides={"small": pl.Int8})


# A memory use of 2 TB, written "2.0 TB". No test can hold 2 TB, so each
# frame below only reports that size.
TWO_TERABYTES = 2 * 1024**4


class _TwoTerabyteValue:
    """A value whose size, as Python reports it, is 2 TB."""

    def __sizeof__(self):
        return TWO_TERABYTES


class _TwoTerabyteFrame(pl.DataFrame):
    """A polars DataFrame whose estimated size is 2 TB, whatever it holds."""

    def estimated_size(self, unit="b"):
        return TWO_TERABYTES


def two_terabytes(library):
    """A frame of one row whose memory use is reported as 2 TB, for library ("pandas" or "polars").

    In pandas, one value of an object column, which pandas' deep memory
    count adds in at the size Python reports for it. In polars, a frame
    whose estimated size is 2 TB, since polars counts the bytes it holds;
    a frame made from it, such as downcast's copy, is a plain polars
    DataFrame again and reports its own size.
    """
    if library == "pandas":
        return pd.DataFrame({"blob": [_TwoTerabyteValue()]})
    return _TwoTerabyteFrame({"blob": [1]})


# Ten rows of integers with a missing value, made pandas' nullable Int64 in
# nullable_integers below (polars holds them as Int64 with a null).
# - "fits": 1 to 9 and a missing value: becomes 32-bit, the missing value kept.
# - "too_big": one past the largest 32-bit integer: stays 64-bit.
NULLABLE_INTEGERS = {
    "fits": [1, 2, 3, 4, 5, 6, 7, 8, 9, None],
    "too_big": [2**31, 1, 2, 3, 4, 5, 6, 7, 8, None],
}


def nullable_integers(library):
    """NULLABLE_INTEGERS for library ("pandas" or "polars").

    pandas' nullable Int64 columns, or polars Int64 columns with a null.
    """
    if library == "pandas":
        return pd.DataFrame(NULLABLE_INTEGERS).astype("Int64")
    return pl.DataFrame(NULLABLE_INTEGERS)


# Every public function that returns a table, called as the demo notebooks
# call it on data_df, the demo data without its text column. Downcasting
# must give the same table. Each call is (function name, arguments, keyword
# arguments), the data coming first.
TABLE_CALLS_ON_THE_DEMO_DATA = [
    ("duplicate_keys", (["customer_id"],), {}),
    ("guess_column_kinds", (), {}),
    ("date_summary", (), {}),
    ("findings", (), {}),
    ("missing_summary", (), {}),
    ("missing_summary", (), {"na_values": [-999, ""]}),
    ("top_missing_together", (), {"na_values": [-999, ""]}),
    ("numeric_summary", (), {}),
    ("categorical_summary", (), {}),
    ("level_counts", (), {}),
    ("level_counts", (), {"columns": ["plan", "job_title", "income"], "top_n": 3}),
    ("similar_levels", (), {}),
    ("cross_table", ("plan", "referral_source"), {}),
    ("cross_table", ("income", "account_type"), {"percent": None, "n_buckets": 4}),
    ("top_correlations", (), {}),
    ("top_correlations", (), {"method": "spearman"}),
    ("top_associations", (), {}),
    ("plot_counts_over_time", ("signup_date",), {}),
    ("plot_counts_over_time", ("signup_date",), {"period": "quarter", "segment": "plan"}),
    ("plot_target_rate_over_time", ("churned", "signup_date"), {}),
    ("calendar_counts", (), {"columns": ["signup_date", "last_updated"]}),
    ("days_between", ("signup_date", "last_updated"), {}),
    ("target_summary", ("churned",), {}),
    ("plot_numeric_by_target", ("churned",), {}),
    ("rank_features", ("churned",), {}),
    ("target_rate_table", ("churned",), {}),
    ("woe_table", ("churned",), {}),
    ("target_rate_by_segment", ("churned", "plan"), {}),
]

# The public functions that return a table but are not called on downcast
# data, with the reason. The text topic module's functions are left out too:
# they run on the text columns, which the notebooks never downcast.
NOT_CALLED_ON_DOWNCAST_DATA = {
    "screen_pii": "runs before downcast, and returns the dataset itself",
    "downcast": "makes the downcast data",
    "quick_models_data": "returns the dataset itself, downcast when it is given downcast data",
}
