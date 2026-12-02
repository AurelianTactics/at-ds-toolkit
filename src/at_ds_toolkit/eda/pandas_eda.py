"""EDA functions for pandas DataFrames.

Mirrored by polars_eda.py: same function names, same arguments (see ADR 0001).
"""

import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display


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


def missing_summary(df: pd.DataFrame, na_values: list | None = None) -> pd.DataFrame:
    """Show and return the missing summary of a dataset.

    One row per column that has at least one missing value, indexed by
    column name, sorted by ``n_missing`` descending (ties keep column order):

    - ``n_missing``: the number of missing values in the column.
    - ``pct_missing``: ``n_missing`` as a percent of all rows (0 to 100).

    Missing means null, NaN or NaT, plus any sentinel listed in
    ``na_values`` (for example ``[-999, ""]``). Each sentinel is checked
    against every column; ``df`` itself is not changed.

    Displays the table and returns it. When nothing is missing, or ``df``
    has no rows, the table is empty but has the same columns.
    """
    if na_values is not None:
        df = df.replace(na_values, float("nan"))
    n_missing = df.isna().sum()
    summary = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / len(df)})
    summary = summary[summary["n_missing"] > 0]
    summary = summary.sort_values("n_missing", ascending=False, kind="stable")
    display(summary)
    return summary

def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Show and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``

    For an all-missing column, ``n_unique`` is 0 and ``top`` and ``top_pct``
    are missing. With no categorical columns, or no rows, the table is empty.

    Displays the table and returns it.
    """
    columns = _categorical_columns(df) if len(df) > 0 else []
    names, n_unique, top, top_pct = [], [], [], []
    for name in columns:
        values = df[name].dropna()
        modes = values.mode()  # the most frequent values, sorted
        names.append(name)
        n_unique.append(values.nunique())
        if len(modes) == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top.append(modes.iloc[0])
            top_pct.append((values == modes.iloc[0]).sum() / len(df) * 100)

    summary = pd.DataFrame(
        {"n_unique": n_unique, "top": top, "top_pct": top_pct}, index=names
    ).astype({"n_unique": "int64", "top": "object", "top_pct": "float64"})
    display(summary)
    return summary


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    An all-missing column of no particular type (pandas ``object``) counts
    as categorical too.
    """
    kinds = ["object", "string", "category", "bool", "boolean"]
    return list(df.select_dtypes(include=kinds).columns)


def numeric_summary(df: pd.DataFrame, percentiles: list[float] | None = None) -> pd.DataFrame:
    """Display and return the numeric summary of a dataset.

    One row per numeric column (integer or float; booleans are not numeric),
    indexed by column name. The columns are pandas ``describe`` statistics,
    count of non-missing values, mean, std, min, the percentiles and max,
    then ``n_zeros`` (values equal to zero) and ``n_unique`` (distinct
    non-missing values).

    ``percentiles`` are fractions between 0 and 1, as in ``describe``,
    e.g. ``[0.01, 0.99]``. The default is ``[0.25, 0.5, 0.75]``. Only the
    requested percentiles appear, labelled as ``describe`` labels them ('1%').

    With no numeric columns, or no rows, the table is empty but has the
    usual columns.
    """
    if percentiles is None:
        percentiles = [0.25, 0.5, 0.75]
    numeric = df[_numeric_columns(df)]
    if numeric.empty:
        summary = pd.DataFrame(columns=_numeric_summary_columns(percentiles))
    else:
        summary = numeric.describe(percentiles=percentiles).T
        summary["n_zeros"] = (numeric == 0).sum()
        summary["n_unique"] = numeric.nunique()
    display(summary)
    return summary


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as ``describe`` does."""
    describe_names = pd.DataFrame({"x": [0.0]}).describe(percentiles=percentiles).index
    return list(describe_names) + ["n_zeros", "n_unique"]


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean."""
    return [
        name
        for name in df.columns
        if pd.api.types.is_integer_dtype(df[name]) or pd.api.types.is_float_dtype(df[name])
    ]


# --- distribution plots ------------------------------------------------------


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


def plot_categorical_distributions(
    df: pd.DataFrame, columns: list[str] | None = None, top_n: int = 10
) -> None:
    """Draw a grid of bar charts, one panel per categorical column, titled with its name.

    Each panel shows the counts of the column's ``top_n`` most frequent
    non-missing values, most frequent at the top; equal counts go to the
    value that sorts first. A column with no values gets an empty panel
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
            sns.barplot(x=counts.to_numpy(), y=list(counts.index), orient="h", ax=ax)
            ax.set_title(name)
            ax.set_xlabel("Count")
        else:
            ax.set_title(f"{name} (all missing)")
    fig.tight_layout()


def _top_counts(column: pd.Series, top_n: int) -> pd.Series:
    """Count the top_n most frequent non-missing values of a column.

    Returns the counts indexed by each value written as text, most frequent
    first; equal counts go to the text that sorts first.
    """
    counts = column.dropna().astype(str).value_counts()
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    return counts.head(top_n)
