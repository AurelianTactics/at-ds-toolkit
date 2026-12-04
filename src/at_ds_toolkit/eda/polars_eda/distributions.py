"""Distribution plots of the numeric and categorical columns of a polars DataFrame."""

import polars as pl
import seaborn as sns

from ._helpers import _categorical_columns, _check_columns, _numeric_columns, _plot_grid, _sample_note, _sample_rows, _top_counts


def plot_numeric_distributions(
    df: pl.DataFrame, columns: list[str] | None = None, max_rows: int = 100_000
) -> None:
    """Draw a grid of histograms, one panel per numeric column, titled with its name.

    Shows each distribution's shape, skew and outliers. Missing values
    (null and NaN) are left out; a column with no values left gets an empty
    panel titled "(all missing)". ``columns`` restricts the plot to those
    numeric columns; by default every numeric column is plotted.

    When ``df`` has more than ``max_rows`` rows, the histograms are drawn
    from a seeded random sample of ``max_rows`` rows (the same sample on
    every run) and the figure title says "sample of N of M rows". With
    ``max_rows`` rows or fewer, every row is plotted and there is no title.

    Returns nothing.
    """
    if columns is None:
        columns = _numeric_columns(df)
    else:
        _check_columns(df, columns, _numeric_columns(df), "numeric")
    if not columns:
        print("No numeric columns to plot.")
        return
    if df.height == 0:
        print("No rows to plot.")
        return
    sample = _sample_rows(df.select(columns), max_rows)
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        values = sample[name].fill_nan(None).drop_nulls().to_numpy()
        sns.histplot(x=values, ax=ax)
        ax.set_title(name if len(values) > 0 else f"{name} (all missing)")
    if sample.height < df.height:
        fig.suptitle(_sample_note(sample.height, df.height))
    fig.tight_layout()


def plot_categorical_distributions(
    df: pl.DataFrame, columns: list[str] | None = None, top_n: int = 10
) -> None:
    """Draw a grid of bar plots, one panel per categorical column, titled with its name.

    Each panel shows the counts of the column's ``top_n`` most frequent
    non-missing values, most frequent at the top; equal counts go to the
    value that sorts first as text. The counts are computed in polars on all rows,
    never on a sample. A column with no values gets an empty panel titled
    "(all missing)". ``columns`` restricts the plot to those categorical
    columns; by default every categorical column is plotted.

    Returns nothing.
    """
    if columns is None:
        columns = _categorical_columns(df)
    else:
        _check_columns(df, columns, _categorical_columns(df), "categorical")
    if not columns:
        print("No categorical columns to plot.")
        return
    if df.height == 0:
        print("No rows to plot.")
        return
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        counts = _top_counts(df[name], top_n)
        if counts.height > 0:
            value_names = [str(value) for value in counts["value"]]
            sns.barplot(x=counts["count"].to_numpy(), y=value_names, orient="h", ax=ax)
            ax.set_title(name)
            ax.set_xlabel("Count")
        else:
            ax.set_title(f"{name} (all missing)")
    fig.tight_layout()
