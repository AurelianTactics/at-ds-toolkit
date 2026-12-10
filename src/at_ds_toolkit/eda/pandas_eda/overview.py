"""Overview of a pandas DataFrame: its size, column types, duplicate rows, duplicate keys and column kinds, the settings filled from the guessed kinds, a downcast copy, and the data the quick models run on."""

import pandas as pd

from ._helpers import _check_columns_exist, _display_form, _show_whole

# The smallest and largest values a 32-bit integer holds.
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def overview(df: pd.DataFrame) -> None:
    """Print the overview of a dataset.

    Shows pandas' own ``info()`` output (rows, columns, each column's dtype
    and non-missing count, memory use), then one line with the number of
    duplicate rows. Every column is listed with its dtype and non-missing
    count, whatever the number of columns and rows: pandas' own limits,
    ``display.max_info_columns`` and ``display.max_info_rows``, would drop
    the lines above 100 columns and the counts above 1,690,785 rows. A
    duplicate row matches an earlier row in every column, so three
    identical rows count as two duplicates.

    Returns nothing.
    """
    df.info(verbose=True, show_counts=True, memory_usage="deep")
    print(f"Duplicate rows: {df.duplicated().sum()}")


def duplicate_keys(df: pd.DataFrame, columns: list[str], top_n: int = 10) -> pd.DataFrame:
    """Display and return the duplicate keys of the key made of columns.

    The key is one column, or several taken together. A duplicate key is a
    value of the key that more than one row has. Rows with a missing value
    in any key column are left out. A column that is not in df raises a
    ValueError naming it. A column named twice is used once.

    Prints how many of the remaining rows share their key with another row,
    and how many duplicate keys there are. When rows were left out for a
    missing key value, prints a second line with their count.

    The table has one row per duplicate key, with a plain 0..n index: the
    key columns, then ``n_rows`` (the rows that have the key). Most rows
    first; ties go to the key that sorts first as text, column by column.
    At most ``top_n`` rows; the printed counts cover every duplicate key.
    With no duplicate keys the table is empty but has its columns.

    Displays the table whole (no index column is added) and returns it.
    """
    _check_columns_exist(df, columns)
    columns = list(dict.fromkeys(columns))
    keys = df[columns].dropna()
    n_left_out = len(df) - len(keys)
    counts = keys.groupby(columns, observed=True).size().rename("n_rows").reset_index()
    duplicates = counts[counts["n_rows"] > 1]
    # Sort by the key written as text, then (stable) by n_rows, most first.
    duplicates = duplicates.sort_values(columns, key=lambda values: values.astype(str))
    duplicates = duplicates.sort_values("n_rows", ascending=False, kind="stable")
    table = duplicates.head(top_n).reset_index(drop=True)
    print(
        f"Rows that share their key with another row: {duplicates['n_rows'].sum()} ({len(duplicates)} duplicate keys)"
    )
    if n_left_out > 0:
        print(f"Rows left out for a missing key value: {n_left_out}")
    _show_whole(_display_form(table))
    return table


def guess_column_kinds(df: pd.DataFrame, min_words: int = 8, min_distinct_pct: float = 95) -> pd.DataFrame:
    """Display and return one guessed kind per column, with the reason for it.

    Each column gets exactly one kind; the first rule that matches wins:

    1. a date dtype is ``date``;
    2. a string column whose non-missing values average ``min_words`` words
       or more is ``text`` (words are the pieces between spaces);
    3. an integer or string column whose distinct values number at least
       ``min_distinct_pct`` percent of all rows is ``key`` (never on a
       dataset with no rows);
    4. an integer or float column is ``numeric``;
    5. anything else is ``categorical``.

    A string column is one whose non-missing values are all strings. An
    integer column with missing values is stored by pandas as floats, so it
    is never a key. Nothing in df is changed.

    The table is indexed by column name, in column order: ``kind`` and
    ``reason``, a short fixed phrase with the number behind the guess.

    Displays the table whole (in display form, starting with a ``column`` column)
    and returns it.
    """
    rows = [_guess_kind(df[name], len(df), min_words, min_distinct_pct) for name in df.columns]
    table = pd.DataFrame(rows, index=df.columns, columns=["kind", "reason"])
    _show_whole(_display_form(table))
    return table


def _guess_kind(column: pd.Series, n_rows: int, min_words: int, min_distinct_pct: float) -> tuple[str, str]:
    """Guess one column's kind by the rules of guess_column_kinds; return (kind, reason)."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return "date", "date dtype"
    is_string = _is_string_column(column)
    if is_string:
        # A word is a run of characters that are not spaces; NaN when no value is present.
        mean_words = column.dropna().str.count(r"\S+").mean()
        if mean_words >= min_words:
            return "text", f"values average {mean_words:.1f} words"
    is_integer = pd.api.types.is_integer_dtype(column)
    n_distinct = column.nunique()
    if (is_string or is_integer) and n_rows > 0 and n_distinct * 100 >= min_distinct_pct * n_rows:
        return "key", f"distinct values number {n_distinct / n_rows * 100:.1f}% of rows"
    if is_integer or pd.api.types.is_float_dtype(column):
        return "numeric", "integer or float dtype"
    return "categorical", "no other kind fits"


def settings_from_guess(
    kinds: pd.DataFrame,
    text_columns: list[str] | None = None,
    key_columns: list[str] | None = None,
    date_column: str | None = None,
) -> tuple[list[str], list[list[str]], str | None]:
    """Return the text columns, the keys and the date column to use, each from the guess unless named.

    kinds is the table of guess_column_kinds. Each setting left as None is
    filled from it, and each named setting is used as given:

    - text_columns: None gives the columns whose kind is text; a list,
      even an empty one, is returned as given.
    - key_columns: None gives each column whose kind is key as a key on its
      own; a list gives one key of those columns; an empty list gives no keys.
    - date_column: None gives the first column whose kind is date, or None
      when there is none; a name is returned as given.

    Prints one line per setting: what is used, and whether it was guessed or
    named. When more than one date column is guessed, prints the others on
    a fourth line. Makes no guess of its own, checks no column against the
    data, and shows no table.

    Returns the text columns (a list), the keys (a list of keys, each a list
    of columns) and the date column (a name, or None), in that order.
    """
    if text_columns is None:
        text_columns = kinds.index[kinds["kind"] == "text"].tolist()
        print(f"Text columns: {text_columns} (guessed)")
    else:
        print(f"Text columns: {text_columns} (named)")

    if key_columns is None:
        key_columns = kinds.index[kinds["kind"] == "key"].tolist()
        keys = [[name] for name in key_columns]  # each guessed key on its own
        print(f"Key columns: {key_columns} (guessed, each a key on its own)")
    else:
        keys = [key_columns] if key_columns else []  # the named columns as one key; an empty list, no key
        print(f"Key columns: {key_columns} (named, one key)")

    if date_column is None:
        date_columns = kinds.index[kinds["kind"] == "date"].tolist()
        date_column = date_columns[0] if date_columns else None
        print(f"Date column: {date_column} (guessed)")
        if len(date_columns) > 1:
            print(f"Other date columns: {date_columns[1:]}")
    else:
        print(f"Date column: {date_column} (named)")

    return text_columns, keys, date_column


def _is_string_column(column: pd.Series) -> bool:
    """True when every non-missing value of column is a string; False when none is present."""
    return pd.api.types.infer_dtype(column, skipna=True) == "string"


def downcast(df: pd.DataFrame, max_distinct_pct: float = 50) -> pd.DataFrame:
    """Return df with its columns downcast, in smaller dtypes that hold exactly the same values, sharing the rest.

    Two rules, and nothing else is changed:

    - a 64-bit integer column becomes 32-bit when every non-missing value
      fits: int64 becomes int32, and pandas' nullable Int64 becomes Int32;
    - a string column becomes a category when its distinct values number
      at most ``max_distinct_pct`` percent of its non-missing rows.

    Floats, booleans, dates, smaller integers and every other column are
    left alone. A string column is one whose non-missing values are all
    strings; a column with no non-missing value is not one. An integer
    column with missing values is stored by pandas as floats, so it is left
    alone, unless it is a nullable Int64 column.

    The columns left alone are not copied: the returned frame shares them
    with df, and holds new columns only for those downcast. df itself is
    not changed.

    Prints one line: how many columns were downcast, of which sort, and the
    memory use (counting every string) before and after. Shows no table.

    Returns the downcast frame.
    """
    # A shallow copy: a new frame that shares every column's data with df. Each
    # downcast column is then replaced by a new one, which leaves df as it was.
    result = df.copy(deep=False)
    to_32_bit = {"int64": "int32", "Int64": "Int32"}
    n_integer = 0
    n_string = 0
    for name in df.columns:
        column = df[name]
        if str(column.dtype) in to_32_bit and column.between(INT32_MIN, INT32_MAX).all():
            result[name] = column.astype(to_32_bit[str(column.dtype)])
            n_integer += 1
        elif _is_string_column(column) and column.nunique() * 100 <= max_distinct_pct * column.notna().sum():
            result[name] = column.astype("category")
            n_string += 1
    before = df.memory_usage(deep=True).sum()
    after = result.memory_usage(deep=True).sum()
    print(
        f"Downcast {n_integer + n_string} of {len(df.columns)} columns:"
        f" {n_integer} integer to 32-bit, {n_string} string to category."
        f" Memory: {_format_bytes(before)} before, {_format_bytes(after)} after."
    )
    return result


def quick_models_data(
    df: pd.DataFrame,
    kinds: pd.DataFrame,
    keys: list[list[str]],
    date_column: str | None,
    pii_columns: list[str],
    drop_pii: bool = False,
) -> pd.DataFrame:
    """Return the data the quick models run on: df without its keys and date columns, and its PII columns if asked.

    kinds is the table of guess_column_kinds; keys and date_column are as
    settings_from_guess returns them. Left out:

    - every column of every key;
    - every column whose kind is date, and date_column when it is not one
      of them;
    - the PII columns, only when drop_pii is True. By default they are
      kept, masked as the rest of the notebook shows them.

    A column to leave out that df does not hold is passed over. df itself
    is not changed. Displays and prints nothing.

    Returns a new pandas DataFrame, the remaining columns in df's order.
    """
    left_out = [name for key in keys for name in key]
    left_out += kinds.index[kinds["kind"] == "date"].tolist()
    if date_column is not None:
        left_out.append(date_column)
    if drop_pii:
        left_out += pii_columns
    return df.drop(columns=[name for name in df.columns if name in left_out])


def _format_bytes(n_bytes: float) -> str:
    """Write a size in bytes the way pandas does, e.g. '1.0 KB'."""
    for unit in ["bytes", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"
