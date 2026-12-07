"""Overview of a pandas DataFrame: its size, column types, duplicate rows and duplicate keys."""

import pandas as pd
from IPython.display import display

from ._helpers import _check_columns_exist, _display_form


def overview(df: pd.DataFrame) -> None:
    """Print the overview of a dataset.

    Shows pandas' own ``info()`` output (rows, columns, each column's dtype
    and non-missing count, memory use), then one line with the number of
    duplicate rows. A duplicate row matches an earlier row in every column,
    so three identical rows count as two duplicates.

    Returns nothing.
    """
    df.info(memory_usage="deep")
    print(f"Duplicate rows: {df.duplicated().sum()}")


def duplicate_keys(df: pd.DataFrame, columns: list[str], top_n: int = 10) -> pd.DataFrame:
    """Display and return the duplicate keys of the key made of columns.

    The key is one column, or several taken together. A duplicate key is a
    value of the key that more than one row has. Rows with a missing value
    in any key column are left out. A column that is not in df raises a
    ValueError naming it.

    Prints how many of the remaining rows share their key with another row,
    and how many duplicate keys there are. When rows were left out for a
    missing key value, prints a second line with their count.

    The table has one row per duplicate key, with a plain 0..n index: the
    key columns, then ``n_rows`` (the rows that have the key). Most rows
    first; ties go to the key that sorts first as text, column by column.
    At most ``top_n`` rows; the printed counts cover every duplicate key.
    With no duplicate keys the table is empty but has its columns.

    Displays the table (no index column is added) and returns it.
    """
    _check_columns_exist(df, columns)
    keys = df[columns].dropna()
    n_left_out = len(df) - len(keys)
    counts = keys.groupby(columns, observed=True).size().rename("n_rows").reset_index()
    duplicates = counts[counts["n_rows"] > 1]
    # Sort by the key written as text, then (stable) by n_rows, most first.
    duplicates = duplicates.sort_values(columns, key=lambda values: values.astype(str))
    duplicates = duplicates.sort_values("n_rows", ascending=False, kind="stable")
    table = duplicates.head(top_n).reset_index(drop=True)
    print(
        f"Rows that share their key with another row: {duplicates['n_rows'].sum()}"
        f" ({len(duplicates)} duplicate keys)"
    )
    if n_left_out > 0:
        print(f"Rows left out for a missing key value: {n_left_out}")
    display(_display_form(table))
    return table
