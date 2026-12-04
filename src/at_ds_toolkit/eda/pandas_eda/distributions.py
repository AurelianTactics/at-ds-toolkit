"""Distribution plots of the numeric and categorical columns of a pandas DataFrame."""

import pandas as pd
import seaborn as sns

from ._helpers import _categorical_columns, _check_columns, _numeric_columns, _plot_grid, _top_counts


def plot_numeric_distributions(df: pd.DataFrame, columns: list[str] | None = None) -> None:
    """Draw a grid of histograms, one panel per numeric column, titled with its name.

    Shows each distribution's shape, skew and outliers. Missing values are
    left out; a column with no values left gets an empty panel titled
    "(all missing)". ``columns`` restricts the plot to those numeric
    columns; by default every numeric column is plotted.

    Returns nothing.
    """
    if columns is None:
        columns = _numeric_columns(df)
    else:
        _check_columns(df, columns, _numeric_columns(df), "numeric")
    if not columns:
        print("No numeric columns to plot.")
        return
    if len(df) == 0:
        print("No rows to plot.")
        return
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        values = df[name].dropna().to_numpy()
        sns.histplot(x=values, ax=ax)
        ax.set_title(name if len(values) > 0 else f"{name} (all missing)")
    fig.tight_layout()


def plot_categorical_distributions(
    df: pd.DataFrame, columns: list[str] | None = None, top_n: int = 10
) -> None:
    """Draw a grid of bar plots, one panel per categorical column, titled with its name.

    Each panel shows the counts of the column's ``top_n`` most frequent
    non-missing values, most frequent at the top; equal counts go to the
    value that sorts first as text. A column with no values gets an empty panel
    titled "(all missing)". ``columns`` restricts the plot to those
    categorical columns; by default every categorical column is plotted.

    Returns nothing.
    """
    if columns is None:
        columns = _categorical_columns(df)
    else:
        _check_columns(df, columns, _categorical_columns(df), "categorical")
    if not columns:
        print("No categorical columns to plot.")
        return
    if len(df) == 0:
        print("No rows to plot.")
        return
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        counts = _top_counts(df[name], top_n)
        if len(counts) > 0:
            value_names = [str(value) for value in counts.index]
            sns.barplot(x=counts.to_numpy(), y=value_names, orient="h", ax=ax)
            ax.set_title(name)
            ax.set_xlabel("Count")
        else:
            ax.set_title(f"{name} (all missing)")
    fig.tight_layout()
