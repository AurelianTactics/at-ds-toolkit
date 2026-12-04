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
    """Display and return the missing summary of a dataset.

    One row per column that has at least one missing value, indexed by
    column name, sorted by ``n_missing`` descending (ties keep column order):

    - ``n_missing``: the number of missing values in the column.
    - ``pct_missing``: ``n_missing`` as a percent of all rows (0 to 100).

    Missing means null, NaN or NaT, plus any sentinel listed in
    ``na_values`` (for example ``[-999, ""]``). Each sentinel is checked
    against every column except boolean columns, where sentinels are never
    applied; ``df`` itself is not changed.

    Displays the table and returns it. When nothing is missing, or ``df``
    has no rows, the table is empty but has the same columns.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    n_missing = df.isna().sum()
    summary = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / len(df)})
    summary = summary[summary["n_missing"] > 0]
    summary = summary.sort_values("n_missing", ascending=False, kind="stable")
    display(summary)
    return summary


def _sentinels_to_missing(df: pd.DataFrame, na_values: list) -> pd.DataFrame:
    """Return a copy of df with every sentinel in na_values replaced by NaN.

    Boolean columns are left alone: a sentinel such as ``True`` or ``1``
    never turns a boolean value into missing.
    """
    df = df.copy()
    for name in df.columns:
        if not pd.api.types.is_bool_dtype(df[name]):
            df[name] = df[name].replace(na_values, float("nan"))
    return df


def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Display and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first as text, whatever the declared order of the categories
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``

    For an all-missing column, ``n_unique`` is 0 and ``top`` and ``top_pct``
    are missing. With no categorical columns, or no rows, the table is empty.

    Displays the table and returns it.
    """
    columns = _categorical_columns(df) if len(df) > 0 else []
    names, n_unique, top, top_pct = [], [], [], []
    for name in columns:
        counts = _top_counts(df[name], 1)
        names.append(name)
        n_unique.append(df[name].nunique())
        if len(counts) == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top.append(counts.index[0])
            top_pct.append(counts.iloc[0] / len(df) * 100)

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
        if 0.5 not in percentiles:
            # pandas 2 describe always adds the median; show only the requested percentiles.
            summary = summary.drop(columns="50%")
        summary["n_zeros"] = (numeric == 0).sum()
        summary["n_unique"] = numeric.nunique()
    display(summary)
    return summary


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as ``describe`` does."""
    describe_names = pd.DataFrame({"x": [0.0]}).describe(percentiles=percentiles).index
    if 0.5 not in percentiles:
        # pandas 2 describe always adds the median; show only the requested percentiles.
        describe_names = describe_names.drop("50%")
    return list(describe_names) + ["n_zeros", "n_unique"]


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean."""
    return [
        name
        for name in df.columns
        if pd.api.types.is_integer_dtype(df[name]) or pd.api.types.is_float_dtype(df[name])
    ]


# --- correlations ---------------------------------------------------------------


def top_correlations(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Display and return the most strongly correlated pairs of numeric columns.

    Up to ``n`` rows with ``column_a``, ``column_b`` and ``correlation``,
    ordered by absolute correlation, strongest first, so a strong negative
    correlation outranks a weaker positive one (ties keep dataset order).
    Each pair appears once, with ``column_a`` the column that comes first
    in ``df``.

    Correlation is Pearson, computed for each pair from the rows where both
    values are present. Numeric columns are integer or float columns
    (booleans are not numeric). Constant columns, and pairs whose
    correlation is undefined, are left out. With fewer than two usable
    numeric columns the table is empty but has the usual columns.

    Displays the table and returns it.
    """
    pairs = _correlation_pairs(df)
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    display(ranked)
    return ranked


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Draw a heatmap of the correlations between numeric columns, each pair once.

    Shows the lower triangle only, annotated, on a fixed colour scale from
    -1 to 1. The values are the ones ``top_correlations`` ranks: Pearson,
    from the rows where both values are present. Constant columns are left
    out; a pair whose correlation is undefined is a blank cell. With nothing
    to plot, prints a one-line message and draws nothing.

    Returns nothing.
    """
    pairs = _correlation_pairs(df)
    if pairs.empty:
        print("No pair of numeric columns has a correlation to plot.")
        return
    used = set(pairs["column_a"]) | set(pairs["column_b"])
    names = [name for name in df.columns if name in used]
    # Rows from the second column on, columns up to the second to last:
    # each pair's cell sits on or below the diagonal.
    matrix = pd.DataFrame(float("nan"), index=names[1:], columns=names[:-1])
    for column_a, column_b, correlation in pairs.itertuples(index=False):
        matrix.loc[column_b, column_a] = correlation

    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f")
    plt.title("Pearson correlation")


def _correlation_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """The Pearson correlation of each pair of numeric columns, in dataset order.

    One row per pair (``column_a`` before ``column_b`` in ``df``), from the
    rows where both values are present. Pairs whose correlation is
    undefined (NaN), including every pair with a constant column, are left out.
    """
    matrix = df[_numeric_columns(df)].corr()
    names = list(matrix.columns)
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            correlation = matrix.loc[column_a, column_b]
            if not pd.isna(correlation):
                rows.append((column_a, column_b, correlation))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return pairs.astype({"correlation": "float64"})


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


# --- features by target ------------------------------------------------------


def plot_numeric_by_target(
    df: pd.DataFrame, target: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """Draw one violin plot per numeric feature, split by the classes of target.

    Shows which features separate the classes. Each panel is titled with
    the feature's name and has one violin per class. The target's distinct
    values are the classes whatever its dtype, so a 0/1 integer target works
    as it is. The target is never plotted as a feature. ``columns``
    restricts the plot to those numeric features; by default every numeric
    column other than the target is plotted.

    Displays and returns a table with one row per feature and class, in
    feature order then sorted class order: ``feature``, ``class``, and the
    ``mean`` and ``median`` of the feature's non-missing values in that class.

    Rows where the target is missing are left out of the plot and the table.
    With no numeric features or no rows, prints a one-line message, draws
    nothing, and displays and returns the empty table.
    """
    if target not in df.columns:
        raise ValueError(f"Column {target!r} is not in the DataFrame.")
    features = [name for name in _numeric_columns(df) if name != target]
    if columns is None:
        columns = features
    else:
        _check_columns(df, columns, features, "numeric feature")
    with_target = df[df[target].notna()]
    table = _means_and_medians_by_class(with_target, target, columns)
    if not columns:
        print("No numeric features to plot.")
        display(table)
        return table
    if len(with_target) == 0:
        print("No rows to plot.")
        display(table)
        return table

    # Classes become text so seaborn treats them as categories, in sorted order.
    class_names = with_target[target].astype(str)
    classes = [str(value) for value in table["class"].unique()]
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        if with_target[name].notna().any():
            sns.violinplot(x=class_names, y=with_target[name], order=classes, ax=ax)
            ax.set_title(name)
        else:
            ax.set_title(f"{name} (all missing)")
        ax.set_xlabel(target)
        ax.set_ylabel("")
    fig.tight_layout()
    display(table)
    return table


def _means_and_medians_by_class(df: pd.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """The mean and median of each feature in columns for each class of target.

    One row per feature and class, in the order of columns, then classes in
    sorted order, with ``feature``, ``class``, ``mean`` and ``median``.
    Missing feature values are ignored; a class with no values of a feature
    gets NaN. Rows whose target is missing must already be left out. With
    no columns or no rows the table is empty but has the same columns.
    """
    if not columns or len(df) == 0:
        empty = pd.DataFrame(columns=["feature", "class", "mean", "median"])
        return empty.astype({"mean": "float64", "median": "float64"})
    parts = []
    for name in columns:
        stats = df.groupby(target, observed=True)[name].agg(["mean", "median"])
        stats = stats.reset_index(names="class")
        stats.insert(0, "feature", name)
        parts.append(stats)
    return pd.concat(parts, ignore_index=True)
