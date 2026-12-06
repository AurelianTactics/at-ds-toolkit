"""Helpers shared by several pandas_eda topic modules."""

import math

import matplotlib.pyplot as plt
import pandas as pd

# Names of the levels that are not one of a column's own values.
OTHER = "(other)"
MISSING = "(missing)"


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    An all-missing column of no particular type (pandas ``object``) counts
    as categorical too.
    """
    kinds = ["object", "string", "category", "bool", "boolean"]
    return list(df.select_dtypes(include=kinds).columns)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean."""
    return [
        name
        for name in df.columns
        if pd.api.types.is_integer_dtype(df[name]) or pd.api.types.is_float_dtype(df[name])
    ]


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


def _check_columns(df: pd.DataFrame, columns: list[str], allowed: list[str], kind: str) -> None:
    """Raise a ValueError naming the first of columns that is not in df or not in allowed.

    ``allowed`` lists the columns of the right kind for the caller, and
    ``kind`` names that kind in the message (e.g. "numeric").
    """
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")
        if name not in allowed:
            raise ValueError(f"Column {name!r} is not a {kind} column.")


def _top_counts(column: pd.Series, top_n: int) -> pd.Series:
    """Count the top_n most frequent non-missing values of a column.

    Returns the counts indexed by the values, most frequent first. Equal
    counts go to the value whose text sorts first, whatever the declared
    order of a category column's categories. Categories that never occur
    are left out.
    """
    counts = column.dropna().value_counts()
    counts = counts[counts > 0]
    # Sort by the values written as text, then (stable) by count, most first.
    counts = counts.sort_index(key=lambda values: values.astype(str))
    counts = counts.sort_values(ascending=False, kind="stable")
    return counts.head(top_n)


def _zero_without_sign(column: pd.Series) -> pd.Series:
    """Return column with -0.0 turned into 0.0, so that every zero shows as "0.0".

    -0.0 equals 0.0 but prints as "-0.0", which would split the zeros'
    rows when values are shown as text. Columns that are not floats are
    returned as they are.
    """
    if pd.api.types.is_float_dtype(column):
        return column.replace(-0.0, 0.0)
    return column


def _display_form(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of table shaped to display where the index is hidden (as in Snowflake).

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
