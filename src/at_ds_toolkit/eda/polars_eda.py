"""EDA functions for polars DataFrames.

Mirrors pandas_eda.py: same function names, same arguments (see ADR 0001).
Where polars and pandas differ, these functions follow pandas.
"""

import pandas as pd
import polars as pl
import polars.selectors as cs
from IPython.display import display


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


def _n_missing(column: pl.Series) -> int:
    """Count the missing values in a column: nulls, plus NaNs in float columns."""
    n_missing = column.null_count()
    if column.dtype.is_float():
        n_missing += column.is_nan().sum()
    return n_missing


def _format_bytes(n_bytes: float) -> str:
    """Write a size in bytes the way pandas does, e.g. '1.0 KB'."""
    for unit in ["bytes", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def categorical_summary(df: pl.DataFrame) -> pd.DataFrame:
    """Show and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is a pandas DataFrame indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``

    For an all-missing column, ``n_unique`` is 0 and ``top`` and ``top_pct``
    are missing. With no categorical columns, or no rows, the table is empty.

    Displays the table and returns it.
    """
    columns = _categorical_columns(df) if df.height > 0 else []
    names, n_unique, top, top_pct = [], [], [], []
    for name in columns:
        values = df[name].drop_nulls()
        # Most frequent first; among equal counts, the value that sorts first.
        counts = values.value_counts().sort(["count", name], descending=[True, False])
        names.append(name)
        n_unique.append(values.n_unique())
        if counts.height == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top_value, top_count = counts.row(0)
            top.append(top_value)
            top_pct.append(top_count / df.height * 100)

    summary = pd.DataFrame(
        {"n_unique": n_unique, "top": top, "top_pct": top_pct}, index=names
    ).astype({"n_unique": "int64", "top": "object", "top_pct": "float64"})
    display(summary)
    return summary


def _categorical_columns(df: pl.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    Polars' category dtypes are Categorical and Enum. An all-missing column
    of no particular type (polars ``Null``) counts as categorical too, as it
    does in pandas.
    """
    kinds = cs.string() | cs.categorical() | cs.enum() | cs.boolean() | cs.by_dtype(pl.Null)
    return df.select(kinds).columns
