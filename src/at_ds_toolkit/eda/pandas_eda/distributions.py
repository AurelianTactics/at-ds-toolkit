"""Distribution plots of the numeric and categorical columns of a pandas DataFrame."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ._helpers import _categorical_columns, _check_columns, _cut_label, _numeric_columns, _top_counts


def plot_numeric_distributions(df: pd.DataFrame, columns: list[str] | None = None) -> None:
    """Draw one 8x4-inch histogram figure per numeric column, titled with its name.

    Shows each distribution's shape, skew and outliers. Missing values are
    left out; a column with no values left gets an empty figure titled
    "(all missing)". ``columns`` restricts the plot to those numeric
    columns; by default every numeric column is plotted. Each figure is
    shown and closed before the next is drawn, in column order.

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
    for name in columns:
        values = df[name].dropna().to_numpy()
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(x=values, ax=ax)
        ax.set_title(name if len(values) > 0 else f"{name} (all missing)")
        fig.tight_layout()
        plt.show()
        plt.close(fig)


def plot_categorical_distributions(
    df: pd.DataFrame, columns: list[str] | None = None, top_n: int = 10
) -> None:
    """Draw one bar plot figure per categorical column, titled with its name.

    Each figure shows the counts of the column's ``top_n`` most frequent
    non-missing values, most frequent at the top; equal counts go to the
    value that sorts first as text. A label longer than 30 characters is cut
    to its first 29 plus "…". A figure is 8 inches wide and 0.35 inch tall
    per bar, at least 3 inches. A column with no values gets an empty figure
    titled "(all missing)". ``columns`` restricts the plot to those
    categorical columns; by default every categorical column is plotted.
    Each figure is shown and closed before the next is drawn, in column order.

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
    for name in columns:
        counts = _top_counts(df[name], top_n)
        fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(counts))))
        if len(counts) > 0:
            value_names = [str(value) for value in counts.index]
            sns.barplot(x=counts.to_numpy(), y=value_names, orient="h", ax=ax)
            # Cut the labels only after drawing, so values that share a cut label keep their own bars.
            ax.set_yticks(range(len(value_names)), labels=[_cut_label(value) for value in value_names])
            ax.set_title(name)
            ax.set_xlabel("Count")
        else:
            ax.set_title(f"{name} (all missing)")
        fig.tight_layout()
        plt.show()
        plt.close(fig)
