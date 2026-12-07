"""Overview of a polars DataFrame: its size, column types, duplicate rows and duplicate keys."""

import pandas as pd
import polars as pl
import polars.selectors as cs
from IPython.display import display

from ._helpers import _check_columns_exist, _display_form, _missing_values_as_in_pandas, _n_missing


def overview(df: pl.DataFrame) -> None:
    """Print the overview of a dataset.

    Shows the number of rows and columns, a table with each column's dtype
    and non-missing count, the estimated memory use, and the number of
    duplicate rows. As in pandas, null and NaN both count as missing.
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

    Displays the table (no index column is added) and returns it.
    """
    _check_columns_exist(df, columns)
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
        f"Rows that share their key with another row: {duplicates['n_rows'].sum()}"
        f" ({duplicates.height} duplicate keys)"
    )
    if n_left_out > 0:
        print(f"Rows left out for a missing key value: {n_left_out}")
    display(_display_form(table))
    return table


def _format_bytes(n_bytes: float) -> str:
    """Write a size in bytes the way pandas does, e.g. '1.0 KB'."""
    for unit in ["bytes", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"
