"""Helpers shared by several polars_eda topic modules."""

import math

import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs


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


def _sample_note(n_sampled: int, n_rows: int) -> str:
    """The figure title for a plot drawn from a sample, e.g. 'sample of 100 of 1,000 rows'."""
    return f"sample of {n_sampled:,} of {n_rows:,} rows"


def _plot_grid(n_panels: int) -> tuple:
    """Make a figure with a grid of n_panels panels, at most three per row.

    Returns the figure and a list of its first n_panels axes, row by row;
    any spare panels in the last row are hidden.
    """
    n_cols = min(n_panels, 3)
    n_rows = math.ceil(n_panels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows), squeeze=False)
    axes = list(axes.flat)
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    return fig, axes[:n_panels]


def _cut_label(label: str) -> str:
    """Cut a plot label longer than 30 characters to its first 29 characters plus '…'."""
    if len(label) > 30:
        return label[:29] + "…"
    return label


def _check_columns(df: pl.DataFrame, columns: list[str], allowed: list[str], kind: str) -> None:
    """Raise a ValueError naming the first of columns that is not in df or not in allowed.

    ``allowed`` lists the columns of the right kind for the caller, and
    ``kind`` names that kind in the message (e.g. "numeric").
    """
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")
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
