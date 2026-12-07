"""Helpers shared by several polars_eda topic modules."""

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import polars.selectors as cs

# Names of the levels that are not one of a column's own values.
OTHER = "(other)"
MISSING = "(missing)"


def _n_missing(column: pl.Series) -> int:
    """Count the missing values in a column: nulls, plus NaNs in float columns."""
    n_missing = column.null_count()
    if column.dtype.is_float():
        n_missing += column.is_nan().sum()
    return n_missing


def _categorical_columns(df: pl.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    Polars' category dtypes are Categorical and Enum. An all-missing column
    of no particular type (polars ``Null``) counts as categorical too, as it
    does in pandas.
    """
    kinds = cs.string() | cs.categorical() | cs.enum() | cs.boolean() | cs.by_dtype(pl.Null)
    return df.select(kinds).columns


def _numeric_columns(df: pl.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean or decimal."""
    return [name for name, dtype in df.schema.items() if dtype.is_integer() or dtype.is_float()]


def _sample_rows(df: pl.DataFrame, max_rows: int) -> pl.DataFrame:
    """Return df when it has max_rows rows or fewer, else a random sample of max_rows rows.

    The sample is seeded, so the same df and max_rows give the same sample
    on every run.
    """
    if df.height <= max_rows:
        return df
    return df.sample(n=max_rows, seed=0)


def _with_sample_note(title: str, n_sampled: int, n_rows: int) -> str:
    """Return a figure's title, with a note in brackets at the end when the plot was drawn from a sample.

    For example 'income (sample of 100 of 1,000 rows)'. When all n_rows
    were plotted (n_sampled equals n_rows), the title is returned as it is.
    """
    if n_sampled < n_rows:
        return f"{title} (sample of {n_sampled:,} of {n_rows:,} rows)"
    return title


def _cut_label(label: str) -> str:
    """Cut a plot label longer than 30 characters to its first 29 characters plus '…'."""
    if len(label) > 30:
        return label[:29] + "…"
    return label


def _show_and_close(fig) -> None:
    """Fit a figure's panels to it, show it, then close it, so the next figure starts afresh."""
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def _check_columns_exist(df: pl.DataFrame, columns: list[str]) -> None:
    """Raise a ValueError naming the first of columns that is not in df."""
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")


def _check_columns(df: pl.DataFrame, columns: list[str], allowed: list[str], kind: str) -> None:
    """Raise a ValueError naming the first of columns that is not in df or not in allowed.

    ``allowed`` lists the columns of the right kind for the caller, and
    ``kind`` names that kind in the message (e.g. "numeric").
    """
    for name in columns:
        _check_columns_exist(df, [name])
        if name not in allowed:
            raise ValueError(f"Column {name!r} is not a {kind} column.")


def _top_counts(column: pl.Series, top_n: int) -> pl.DataFrame:
    """Count the top_n most frequent non-missing values of a column.

    Returns a polars DataFrame with the column's values (``value``) and
    their ``count``, most frequent first. Equal counts go to the value whose
    text sorts first, whatever the declared order of an Enum column's
    categories (as in the pandas module).
    """
    counts = column.drop_nulls().rename("value").value_counts()
    # Sort by count, most first; among equal counts, by the value written as text.
    counts = counts.sort([pl.col("count"), pl.col("value").cast(pl.String)], descending=[True, False])
    return counts.head(top_n)


def _missing_values_as_in_pandas(df: pl.DataFrame) -> pl.DataFrame:
    """Store df's missing values as pandas would, so both packages show the same levels.

    NaN becomes null, so that it counts as missing. An integer column with
    missing values anywhere (for the target module, even only in rows whose
    target is missing) becomes floats, as pandas stores it, so that its
    levels read "1.0" in both packages.
    """
    df = df.with_columns(cs.float().fill_nan(None))
    with_missing = [
        name for name, dtype in df.schema.items() if dtype.is_integer() and df[name].null_count() > 0
    ]
    return df.with_columns(pl.col(with_missing).cast(pl.Float64))


def _zero_without_sign(column: pl.Series) -> pl.Series:
    """Return column with -0.0 turned into 0.0, so that every zero shows as "0.0".

    -0.0 equals 0.0 but prints as "-0.0", which would split the zeros'
    rows when values are shown as text. Columns that are not floats are
    returned as they are.
    """
    if column.dtype.is_float():
        return column.replace(-0.0, 0.0)
    return column


def _display_form(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a pandas table shaped to display where the index is hidden (as in Snowflake).

    The polars summaries are pandas tables, so this is the pandas module's
    helper, unchanged:

    - Two-level column headers become one, written ``segment | statistic``
      (for example ``female | n``).
    - The index becomes plain columns, first: an unnamed index becomes a
      ``column`` column, a named one keeps its names (such as ``feature`` and
      ``level``). A plain 0..n index is left as it is.
    - Floats are rounded to 3 decimals.

    table itself is not changed.
    """
    shown = table.copy()
    if shown.columns.nlevels == 2:
        shown.columns = [f"{segment} | {statistic}" for segment, statistic in shown.columns]
    if not _is_plain_index(shown.index):
        if shown.index.nlevels == 1 and shown.index.name is None:
            shown = shown.rename_axis("column")
        shown = shown.reset_index()
    return shown.round(3)


def _is_plain_index(index: pd.Index) -> bool:
    """True when index is an unnamed range that numbers the rows 0, 1, 2, ... in order.

    An empty index of column names is not plain, so an empty summary still
    displays its ``column`` column.
    """
    return (
        isinstance(index, pd.RangeIndex)
        and index.name is None
        and index.equals(pd.RangeIndex(len(index)))
    )
