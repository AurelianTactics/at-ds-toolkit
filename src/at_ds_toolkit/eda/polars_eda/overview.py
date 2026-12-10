"""Overview of a polars DataFrame: its size, column types, duplicate rows, duplicate keys and column kinds, the settings filled from the guessed kinds, a downcast copy, and the data the quick models run on."""

import pandas as pd
import polars as pl
import polars.selectors as cs

from ._helpers import (
    _check_columns_exist,
    _display_form,
    _missing_values_as_in_pandas,
    _n_missing,
    _sample_and_print_note,
    _show_whole,
)

# The smallest and largest values a 32-bit integer holds.
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def overview(df: pl.DataFrame) -> None:
    """Print the overview of a dataset.

    Shows the number of rows and columns, a table with each column's dtype
    and non-missing count (every column, whatever the number of columns and
    rows), the estimated memory use, and the number of duplicate rows. As in pandas, null and NaN both count as missing.
    A duplicate row matches an earlier row in every column, so three
    identical rows count as two duplicates.

    Returns nothing.
    """
    names = df.columns
    dtypes = [str(dtype) for dtype in df.dtypes]
    name_width = max([len("Column")] + [len(name) for name in names])
    dtype_width = max([len("Dtype")] + [len(dtype) for dtype in dtypes])

    print(f"Rows: {df.height}")
    print(f"Columns: {df.width}")
    print(f"{'Column':<{name_width}}  {'Dtype':<{dtype_width}}  Non-missing")
    for name, dtype in zip(names, dtypes):
        non_missing = df.height - _n_missing(df[name])
        print(f"{name:<{name_width}}  {dtype:<{dtype_width}}  {non_missing}")
    print(f"Memory use: {_format_bytes(df.estimated_size())}")
    print(f"Duplicate rows: {df.height - df.n_unique()}")


def duplicate_keys(df: pl.DataFrame, columns: list[str], top_n: int = 10) -> pd.DataFrame:
    """Display and return the duplicate keys of the key made of columns, as a pandas DataFrame.

    The key is one column, or several taken together. A duplicate key is a
    value of the key that more than one row has. Rows with a missing value
    in any key column are left out; as in pandas, null and NaN both count
    as missing. A column that is not in df raises a ValueError naming it.
    A column named twice is used once.

    Prints how many of the remaining rows share their key with another row,
    and how many duplicate keys there are. When rows were left out for a
    missing key value, prints a second line with their count.

    The table has one row per duplicate key, with a plain 0..n index: the
    key columns, then ``n_rows`` (the rows that have the key). Most rows
    first; ties go to the key that sorts first as text, column by column.
    At most ``top_n`` rows; the printed counts cover every duplicate key.
    With no duplicate keys the table is empty but has its columns. As in
    pandas, an integer key column with missing values is shown as floats,
    and a date key column as nanosecond datetimes (``datetime64[ns]``).

    Displays the table whole (no index column is added) and returns it.
    """
    _check_columns_exist(df, columns)
    columns = list(dict.fromkeys(columns))
    # Store values as pandas would, so both packages show the same keys.
    keys = _missing_values_as_in_pandas(df.select(columns)).drop_nulls()
    n_left_out = df.height - keys.height
    counts = keys.group_by(columns).len(name="n_rows")
    duplicates = counts.filter(pl.col("n_rows") > 1).with_columns(pl.col("n_rows").cast(pl.Int64))
    # Sort by n_rows, most first; among equal n_rows, by the key written as text.
    duplicates = duplicates.sort(
        [pl.col("n_rows")] + [pl.col(name).cast(pl.String) for name in columns],
        descending=[True] + [False] * len(columns),
    )
    # pandas holds dates, with or without times, as nanosecond datetimes.
    top = duplicates.head(top_n).with_columns((cs.date() | cs.datetime()).cast(pl.Datetime("ns")))
    table = pd.DataFrame({name: top[name].to_numpy() for name in top.columns})
    print(
        f"Rows that share their key with another row: {duplicates['n_rows'].sum()} ({duplicates.height} duplicate keys)"
    )
    if n_left_out > 0:
        print(f"Rows left out for a missing key value: {n_left_out}")
    _show_whole(_display_form(table))
    return table


def guess_column_kinds(df: pl.DataFrame, min_words: int = 8, min_distinct_pct: float = 95) -> pd.DataFrame:
    """Display and return one guessed kind per column, with the reason for it, as a pandas DataFrame.

    Each column gets exactly one kind; the first rule that matches wins:

    1. a date dtype (Date or Datetime) is ``date``;
    2. a string column whose non-missing values average ``min_words`` words
       or more is ``text`` (words are the pieces between spaces);
    3. an integer or string column whose distinct values number at least
       ``min_distinct_pct`` percent of all rows is ``key`` (never on a
       dataset with no rows);
    4. an integer or float column is ``numeric``;
    5. anything else is ``categorical``.

    As in pandas, an integer column with missing values counts as floats,
    so it is never a key, and NaN counts as missing. Nothing in df is
    changed.

    The table is indexed by column name, in column order: ``kind`` and
    ``reason``, a short fixed phrase with the number behind the guess.

    Displays the table whole (in display form, starting with a ``column`` column)
    and returns it.
    """
    # Store values as pandas would, so both packages guess the same kinds.
    as_in_pandas = _missing_values_as_in_pandas(df)
    rows = [_guess_kind(as_in_pandas[name], df.height, min_words, min_distinct_pct) for name in df.columns]
    table = pd.DataFrame(rows, index=pd.Index(df.columns, dtype=object), columns=["kind", "reason"])
    _show_whole(_display_form(table))
    return table


def settings_from_guess(
    kinds: pd.DataFrame,
    text_columns: list[str] | None = None,
    key_columns: list[str] | None = None,
    date_column: str | None = None,
) -> tuple[list[str], list[list[str]], str | None]:
    """Return the text columns, the keys and the date column to use, each from the guess unless named.

    kinds is the table of guess_column_kinds, a pandas DataFrame in this
    package too, so this function is the same plain pandas as the pandas
    version. Each setting left as None is filled from it, and each named
    setting is used as given:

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


def _guess_kind(column: pl.Series, n_rows: int, min_words: int, min_distinct_pct: float) -> tuple[str, str]:
    """Guess one column's kind by the rules of guess_column_kinds; return (kind, reason)."""
    if column.dtype == pl.Date or column.dtype == pl.Datetime:
        return "date", "date dtype"
    is_string = column.dtype == pl.String
    if is_string:
        # A word is a run of characters that are not spaces; None when no value is present.
        mean_words = column.drop_nulls().str.count_matches(r"\S+").mean()
        if mean_words is not None and mean_words >= min_words:
            return "text", f"values average {mean_words:.1f} words"
    is_integer = column.dtype.is_integer()
    n_distinct = column.drop_nulls().n_unique()
    if (is_string or is_integer) and n_rows > 0 and n_distinct * 100 >= min_distinct_pct * n_rows:
        return "key", f"distinct values number {n_distinct / n_rows * 100:.1f}% of rows"
    if is_integer or column.dtype.is_float():
        return "numeric", "integer or float dtype"
    return "categorical", "no other kind fits"


def downcast(df: pl.DataFrame, max_distinct_pct: float = 50) -> pl.DataFrame:
    """Return a copy of df with its columns downcast: in smaller dtypes that hold exactly the same values.

    Two rules, and nothing else is changed:

    - a 64-bit integer column (Int64) becomes 32-bit (Int32) when every
      non-missing value fits;
    - a string column becomes a category (Categorical) when its distinct
      values number at most ``max_distinct_pct`` percent of its
      non-missing rows.

    Floats, booleans, dates, smaller integers and every other column are
    left alone. A string column with no non-missing value is left alone. An
    integer column with missing values keeps its nulls; pandas stores it as
    floats and leaves it alone (unless it is pandas' nullable Int64), so the
    two packages may downcast different columns, but the values are the
    same. df itself is not changed.

    Prints one line: how many columns were downcast, of which sort, and the
    estimated memory use before and after. Shows no table.

    Returns the copy as a polars DataFrame, to be passed to the other
    polars functions.
    """
    casts = []
    n_integer = 0
    n_string = 0
    for name in df.columns:
        column = df[name]
        if column.dtype == pl.Int64 and column.is_between(INT32_MIN, INT32_MAX).all():
            casts.append(pl.col(name).cast(pl.Int32))
            n_integer += 1
        elif column.dtype == pl.String:
            n_non_missing = column.len() - column.null_count()
            n_distinct = column.drop_nulls().n_unique()
            if n_non_missing > 0 and n_distinct * 100 <= max_distinct_pct * n_non_missing:
                casts.append(pl.col(name).cast(pl.Categorical))
                n_string += 1
    result = df.with_columns(casts)
    print(
        f"Downcast {n_integer + n_string} of {df.width} columns:"
        f" {n_integer} integer to 32-bit, {n_string} string to category."
        f" Memory: {_format_bytes(df.estimated_size())} before,"
        f" {_format_bytes(result.estimated_size())} after."
    )
    return result


def quick_models_data(
    df: pl.DataFrame,
    kinds: pd.DataFrame,
    keys: list[list[str]],
    date_column: str | None,
    pii_columns: list[str],
    drop_pii: bool = False,
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """Return the data the quick models run on, as a pandas DataFrame: df without its keys and date columns.

    kinds is the table of guess_column_kinds; keys and date_column are as
    settings_from_guess returns them. Left out:

    - every column of every key;
    - every column whose kind is date, and date_column when it is not one
      of them;
    - the PII columns, only when drop_pii is True. By default they are
      kept, masked as the rest of the notebook shows them.

    A column to leave out that df does not hold is passed over. df itself
    is not changed. Displays nothing.

    When df has more than ``max_rows`` rows, a seeded random sample of
    ``max_rows`` rows is taken (the same sample on every run), and
    "(sample of N of M rows)" is printed. With fewer, every row is kept, in
    order, and nothing is printed.

    Returns a new pandas DataFrame, the remaining columns in df's order,
    for the modelling package, which is pandas only. (polars' own to_pandas
    needs pyarrow, which the toolkit does not install.)
    """
    left_out = [name for key in keys for name in key]
    left_out += kinds.index[kinds["kind"] == "date"].tolist()
    if date_column is not None:
        left_out.append(date_column)
    if drop_pii:
        left_out += pii_columns
    kept = [name for name in df.columns if name not in left_out]
    sample = _sample_and_print_note(df, kept, max_rows)
    return pd.DataFrame(sample.to_dict(as_series=False))


def _format_bytes(n_bytes: float) -> str:
    """Write a size in bytes the way pandas does, e.g. '1.0 KB'."""
    for unit in ["bytes", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"
