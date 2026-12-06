"""Helpers shared by several pandas_eda topic modules."""

import math

import matplotlib.pyplot as plt
import pandas as pd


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
