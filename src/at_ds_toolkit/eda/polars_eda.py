"""EDA functions for polars DataFrames.

Mirrors pandas_eda.py: same function names, same arguments (see ADR 0001).
Where polars and pandas differ, these functions follow pandas.
"""

import math

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import polars.selectors as cs
import seaborn as sns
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


def missing_summary(df: pl.DataFrame, na_values: list | None = None) -> pd.DataFrame:
    """Display and return the missing summary of a dataset.

    One row per column that has at least one missing value, indexed by
    column name, sorted by ``n_missing`` descending (ties keep column order):

    - ``n_missing``: the number of missing values in the column.
    - ``pct_missing``: ``n_missing`` as a percent of all rows (0 to 100).

    Missing means null or NaN (both are counted, as in pandas), plus any
    sentinel listed in ``na_values`` (for example ``[-999, ""]``). Number
    sentinels are checked against integer and float columns, text sentinels
    against string and categorical columns. Sentinels are never applied to
    boolean columns. ``df`` itself is not changed.

    Displays the table and returns it as a pandas DataFrame, shaped like
    the pandas module's result. When nothing is missing, or ``df`` has no
    rows, the table is empty but has the same columns.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    n_missing = pd.Series({name: _n_missing(df[name]) for name in df.columns}, dtype="int64")
    summary = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / df.height})
    summary = summary[summary["n_missing"] > 0]
    summary = summary.sort_values("n_missing", ascending=False, kind="stable")
    display(summary)
    return summary


def _sentinels_to_missing(df: pl.DataFrame, na_values: list) -> pl.DataFrame:
    """Return a copy of df with every sentinel in na_values replaced by null.

    Number sentinels apply to integer and float columns, text sentinels to
    string and categorical columns. Boolean and other columns are left alone,
    as in the pandas module. Comparing a column with a sentinel of the wrong
    kind raises in polars, which is why the sentinels are split.
    """
    numbers = [v for v in na_values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    texts = [v for v in na_values if isinstance(v, str)]
    replaced = []
    for name, dtype in df.schema.items():
        column = pl.col(name)
        if (dtype.is_integer() or dtype.is_float()) and numbers:
            # True where the value equals any of the number sentinels.
            is_sentinel = pl.any_horizontal([column == number for number in numbers])
        elif (dtype == pl.String or dtype == pl.Categorical or dtype == pl.Enum) and texts:
            is_sentinel = column.is_in(texts)
        else:
            continue
        # In pandas terms: column.mask(is_sentinel), i.e. null where is_sentinel, else the value.
        without_sentinels = pl.when(is_sentinel).then(None).otherwise(column)
        replaced.append(without_sentinels.alias(name))
    return df.with_columns(replaced)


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


def categorical_summary(df: pl.DataFrame) -> pd.DataFrame:
    """Display and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is a pandas DataFrame indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first as text, whatever the declared order of the categories
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``

    For an all-missing column, ``n_unique`` is 0 and ``top`` and ``top_pct``
    are missing. With no categorical columns, or no rows, the table is empty.

    Displays the table and returns it.
    """
    columns = _categorical_columns(df) if df.height > 0 else []
    names, n_unique, top, top_pct = [], [], [], []
    for name in columns:
        counts = _top_counts(df[name], 1)
        names.append(name)
        n_unique.append(df[name].drop_nulls().n_unique())
        if counts.height == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top_value, top_count = counts.row(0)
            top.append(top_value)
            top_pct.append(top_count / df.height * 100)

    summary = pd.DataFrame(
        {"n_unique": n_unique, "top": top, "top_pct": top_pct}, index=names
    ).astype({"n_unique": "int64", "top": "object", "top_pct": "float64"})
    display(summary)
    return summary


def _categorical_columns(df: pl.DataFrame) -> list[str]:
    """Name the categorical columns: string, category and boolean columns.

    Polars' category dtypes are Categorical and Enum. An all-missing column
    of no particular type (polars ``Null``) counts as categorical too, as it
    does in pandas.
    """
    kinds = cs.string() | cs.categorical() | cs.enum() | cs.boolean() | cs.by_dtype(pl.Null)
    return df.select(kinds).columns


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
    names = _numeric_columns(df)
    if df.height == 0 or not names:
        summary = pd.DataFrame(columns=_numeric_summary_columns(percentiles))
    else:
        rows = {name: _numeric_statistics(df[name], percentiles) for name in names}
        summary = pd.DataFrame.from_dict(rows, orient="index", dtype="float64")
        summary = summary.astype({"n_zeros": "int64", "n_unique": "int64"})
    display(summary)
    return summary


def _numeric_statistics(column: pl.Series, percentiles: list[float]) -> dict:
    """One numeric column's row of the numeric summary, ignoring null and NaN.

    Returns a dict from table column name to value, in table order: count,
    mean, std, min, the percentiles (sorted and labelled as ``describe``
    does, e.g. '25%'), max, n_zeros, n_unique. Statistics that do not exist
    (the mean of no values, the std of one value) are None.
    """
    values = column.fill_nan(None).drop_nulls()
    statistics = {
        "count": values.len(),
        "mean": values.mean(),
        "std": values.std(),
        "min": values.min(),
    }
    for label, p in zip(_percentile_labels(percentiles), sorted(percentiles)):
        statistics[label] = values.quantile(p, interpolation="linear")
    statistics["max"] = values.max()
    statistics["n_zeros"] = (values == 0).sum()
    statistics["n_unique"] = values.n_unique()
    return statistics


def _percentile_labels(percentiles: list[float]) -> list[str]:
    """The percentiles labelled as pandas ``describe`` labels them, in sorted order (e.g. '25%')."""
    return [name for name in _numeric_summary_columns(percentiles) if name.endswith("%")]


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as pandas ``describe`` does."""
    describe_names = pd.DataFrame({"x": [0.0]}).describe(percentiles=percentiles).index
    if 0.5 not in percentiles:
        # pandas 2 describe always adds the median; show only the requested percentiles.
        describe_names = describe_names.drop("50%")
    return list(describe_names) + ["n_zeros", "n_unique"]


def _numeric_columns(df: pl.DataFrame) -> list[str]:
    """Names of the numeric columns: integer or float dtype, not boolean or decimal."""
    return [name for name, dtype in df.schema.items() if dtype.is_integer() or dtype.is_float()]


# --- correlations ---------------------------------------------------------------


def top_correlations(df: pl.DataFrame, n: int = 10) -> pd.DataFrame:
    """Display and return the most strongly correlated pairs of numeric columns.

    Up to ``n`` rows with ``column_a``, ``column_b`` and ``correlation``,
    ordered by absolute correlation, strongest first, so a strong negative
    correlation outranks a weaker positive one (ties keep dataset order).
    Each pair appears once, with ``column_a`` the column that comes first
    in ``df``.

    Correlation is Pearson, computed in polars on all rows, for each pair
    from the rows where both values are present (null and NaN both count as
    missing, as in pandas). Numeric columns are integer or float columns
    (booleans are not numeric). Constant columns, and pairs whose
    correlation is undefined, are left out. With fewer than two usable
    numeric columns the table is empty but has the usual columns.

    Displays the table and returns it as a pandas DataFrame.
    """
    pairs = _correlation_pairs(df)
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    display(ranked)
    return ranked


def plot_correlation_heatmap(df: pl.DataFrame) -> None:
    """Draw a heatmap of the correlations between numeric columns, each pair once.

    Shows the lower triangle only, annotated, on a fixed colour scale from
    -1 to 1. The values are the ones ``top_correlations`` ranks: Pearson,
    computed in polars on all rows, from the rows where both values are
    present. Constant columns are left out; a pair whose correlation is
    undefined is a blank cell. With nothing to plot, prints a one-line
    message and draws nothing.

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


def _correlation_pairs(df: pl.DataFrame) -> pd.DataFrame:
    """The Pearson correlation of each pair of numeric columns, in dataset order.

    Computed in polars on all rows. One row per pair (``column_a`` before
    ``column_b`` in ``df``), from the rows where both values are present:
    ``pl.corr`` skips rows with a null, so NaN is turned into null first.
    Pairs whose correlation is undefined (NaN, or None when no rows
    overlap), including every pair with a constant column, are left out.
    Returned as a pandas DataFrame.
    """
    names = _numeric_columns(df)
    # Turn NaN into missing (null) so polars matches pandas.
    numeric = df.select(names).with_columns(cs.float().fill_nan(None))
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            correlation = numeric.select(pl.corr(column_a, column_b)).item()
            if not pd.isna(correlation):
                rows.append((column_a, column_b, correlation))
    table = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return table.astype({"correlation": "float64"})


# --- distribution plots ------------------------------------------------------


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


# --- features by target ------------------------------------------------------


def plot_numeric_by_target(
    df: pl.DataFrame, target: str, columns: list[str] | None = None, max_rows: int = 100_000
) -> pd.DataFrame:
    """Draw one violin plot per numeric feature, split by the classes of target.

    Shows which features separate the classes. Each panel is titled with
    the feature's name and has one violin per class. The target's distinct
    values are the classes whatever its dtype, so a 0/1 integer target works
    as it is. The target is never plotted as a feature. ``columns``
    restricts the plot to those numeric features; by default every numeric
    column other than the target is plotted.

    Displays and returns a pandas table with one row per feature and class,
    in feature order then sorted class order: ``feature``, ``class``, and
    the ``mean`` and ``median`` of the feature's non-missing values in that
    class. The table is computed in polars on all rows, never on a sample.

    Rows where the target is missing are left out of the plot and the table.
    As in pandas, null and NaN both count as missing.

    When more than ``max_rows`` rows have a target, the violins are drawn
    from a seeded random sample of ``max_rows`` of them (the same sample on
    every run) and the figure title says "sample of N of M rows".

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
    # Turn NaN into missing (null) so polars matches pandas; then drop rows with no target.
    with_target = df.select(target, *columns).with_columns(cs.float().fill_nan(None))
    with_target = with_target.filter(pl.col(target).is_not_null())
    table = _means_and_medians_by_class(with_target, target, columns)
    if not columns:
        print("No numeric features to plot.")
        display(table)
        return table
    if with_target.height == 0:
        print("No rows to plot.")
        display(table)
        return table

    sample = _sample_rows(with_target, max_rows)
    # Classes become text so seaborn treats them as categories, in sorted order.
    class_names = [str(value) for value in sample[target]]
    classes = [str(value) for value in table["class"].unique()]
    fig, axes = _plot_grid(len(columns))
    for ax, name in zip(axes, columns):
        if sample[name].null_count() < sample.height:
            sns.violinplot(x=class_names, y=sample[name].to_numpy(), order=classes, ax=ax)
            ax.set_title(name)
        else:
            ax.set_title(f"{name} (all missing)")
        ax.set_xlabel(target)
    if sample.height < with_target.height:
        fig.suptitle(_sample_note(sample.height, with_target.height))
    fig.tight_layout()
    display(table)
    return table


def _means_and_medians_by_class(df: pl.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """The mean and median of each feature in columns for each class of target.

    Computed in polars; returned as a pandas DataFrame with one row per
    feature and class, in the order of columns, then classes in sorted
    order, with ``feature``, ``class``, ``mean`` and ``median``. Null
    feature values are ignored; a class with no values of a feature gets
    NaN. NaN must already be null, and rows whose target is missing must
    already be left out (polars keeps a null class, pandas does not). With
    no columns or no rows the table is empty but has the same columns.
    """
    if not columns or df.height == 0:
        empty = pd.DataFrame(columns=["feature", "class", "mean", "median"])
        return empty.astype({"mean": "float64", "median": "float64"})
    parts = []
    for name in columns:
        # Rename the two columns first, so a target named "mean" or "median"
        # cannot clash with the statistics.
        pair = df.select(pl.col(target).alias("class"), pl.col(name).alias("value"))
        stats = pair.group_by("class").agg(
            pl.col("value").mean().alias("mean"), pl.col("value").median().alias("median")
        )
        stats = stats.sort("class")
        part = pd.DataFrame(
            {
                "feature": name,
                "class": stats["class"].to_numpy(),
                "mean": stats["mean"].to_numpy(),
                "median": stats["median"].to_numpy(),
            }
        )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
