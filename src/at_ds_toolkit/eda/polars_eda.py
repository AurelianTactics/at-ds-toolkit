"""EDA functions for polars DataFrames.

Mirrors pandas_eda.py: same function names, same arguments (see ADR 0001).
Where polars and pandas differ, these functions follow pandas.
"""

import pandas as pd
import polars as pl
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


def numeric_summary(df: pl.DataFrame, percentiles: list[float] | None = None) -> pd.DataFrame:
    """Display and return the numeric summary of a dataset, as a pandas DataFrame.

    One row per numeric column (integer or float; booleans are not numeric),
    indexed by column name. The columns match pandas ``describe``: count of
    non-missing values, mean, std, min, the percentiles and max, then
    ``n_zeros`` (values equal to zero) and ``n_unique`` (distinct
    non-missing values). As in pandas, null and NaN both count as missing,
    std is the sample standard deviation, and percentiles use linear
    interpolation.

    ``percentiles`` are fractions between 0 and 1, as in ``describe``,
    e.g. ``[0.01, 0.99]``. The default is ``[0.25, 0.5, 0.75]``. Only the
    requested percentiles appear, labelled as ``describe`` labels them ('1%').

    With no numeric columns, or no rows, the table is empty but has the
    usual columns.
    """
    if percentiles is None:
        percentiles = [0.25, 0.5, 0.75]
    columns = _numeric_summary_columns(percentiles)
    names = _numeric_columns(df)
    if df.height == 0 or not names:
        summary = pd.DataFrame(columns=columns)
    else:
        rows = {name: _numeric_statistics(df[name], percentiles) for name in names}
        summary = pd.DataFrame.from_dict(rows, orient="index", columns=columns, dtype="float64")
        summary = summary.astype({"n_zeros": "int64", "n_unique": "int64"})
    display(summary)
    return summary


def _numeric_statistics(column: pl.Series, percentiles: list[float]) -> list:
    """One numeric column's row of the numeric summary, ignoring null and NaN.

    In table order: count, mean, std, min, the percentiles (sorted, as
    ``describe`` sorts them), max, n_zeros, n_unique. Statistics that do
    not exist (the mean of no values, the std of one value) are None.
    """
    values = column.fill_nan(None).drop_nulls()
    return [
        values.len(),
        values.mean(),
        values.std(),
        values.min(),
        *[values.quantile(p, interpolation="linear") for p in sorted(percentiles)],
        values.max(),
        (values == 0).sum(),
        values.n_unique(),
    ]


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as pandas ``describe`` does."""
    describe_names = pd.DataFrame({"x": [0.0]}).describe(percentiles=percentiles).index
    return list(describe_names) + ["n_zeros", "n_unique"]


def _numeric_columns(df: pl.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean or decimal."""
    return [name for name, dtype in df.schema.items() if dtype.is_integer() or dtype.is_float()]
