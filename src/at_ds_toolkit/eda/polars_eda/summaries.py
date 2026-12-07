"""Categorical and numeric summaries, and level counts, of a polars DataFrame, returned as pandas DataFrames."""

import pandas as pd
import polars as pl
import polars.selectors as cs
from IPython.display import display

from ._helpers import (
    MISSING,
    OTHER,
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _column_levels,
    _display_form,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _top_counts,
    _zero_without_sign,
)


def categorical_summary(df: pl.DataFrame, rare_pct: float = 1) -> pd.DataFrame:
    """Display and return the categorical summary: one row per categorical column.

    Categorical columns are string, category and boolean columns. The table
    is a pandas DataFrame indexed by column name, with:

    - ``n_unique``: the number of distinct non-missing values
    - ``top``: the most frequent non-missing value; on a tie, the value that
      sorts first as text, whatever the declared order of the categories
    - ``top_pct``: the percent of all rows (0 to 100) holding ``top``
    - ``n_rare``: the number of rare levels, the distinct non-missing
      values each held by less than ``rare_pct`` percent (0 to 100) of all
      rows

    For an all-missing column, ``n_unique`` and ``n_rare`` are 0 and ``top``
    and ``top_pct`` are missing. With no categorical columns, or no rows,
    the table is empty.

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision.
    """
    columns = _categorical_columns(df) if df.height > 0 else []
    names, n_unique, top, top_pct, n_rare = [], [], [], [], []
    for name in columns:
        counts = _top_counts(df[name], 1)
        names.append(name)
        n_unique.append(df[name].drop_nulls().n_unique())
        n_rare.append(_count_rare_levels(df[name], rare_pct))
        if counts.height == 0:
            top.append(None)
            top_pct.append(float("nan"))
        else:
            top_value, top_count = counts.row(0)
            top.append(top_value)
            top_pct.append(top_count / df.height * 100)

    summary = pd.DataFrame(
        {"n_unique": n_unique, "top": top, "top_pct": top_pct, "n_rare": n_rare}, index=names
    ).astype({"n_unique": "int64", "top": "object", "top_pct": "float64", "n_rare": "int64"})
    display(_display_form(summary))
    return summary


def _count_rare_levels(column: pl.Series, rare_pct: float) -> int:
    """Count the distinct non-missing values of column each held by less than rare_pct percent of all its rows."""
    counts = _top_counts(column, column.len())["count"]
    return int((counts / column.len() * 100 < rare_pct).sum())


def numeric_summary(df: pl.DataFrame, percentiles: list[float] | None = None) -> pd.DataFrame:
    """Display and return the numeric summary of a dataset, as a pandas DataFrame.

    One row per numeric column (integer or float; booleans are not numeric),
    indexed by column name. The columns match pandas ``describe``: count of
    non-missing values, mean, std, min, the percentiles and max, then
    ``n_zeros`` (values equal to zero) and ``n_unique`` (distinct
    non-missing values), then:

    - ``skew``: the sample skewness, as pandas ``skew`` gives it. Above 0,
      the column has a long tail of large values; below 0, of small ones.
      0 for a column with a single distinct value, missing with fewer than
      three values.
    - ``n_outliers``: the outliers, values more than 1.5 times the
      interquartile range (75% less 25%) below the first quartile or above
      the third, with quartiles by linear interpolation, whatever the
      requested percentiles. The values a box plot marks.

    As in pandas, null and NaN both count as missing, std is the sample
    standard deviation, and percentiles use linear interpolation.

    ``percentiles`` are fractions between 0 and 1, as in ``describe``,
    e.g. ``[0.01, 0.99]``. The default is ``[0.25, 0.5, 0.75]``. Only the
    requested percentiles appear, labelled as ``describe`` labels them ('1%').

    With no numeric columns, or no rows, the table is empty but has the
    usual columns.

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals and with ``count`` as a whole number; returns it
    indexed, at full precision.
    """
    if percentiles is None:
        percentiles = [0.25, 0.5, 0.75]
    names = _numeric_columns(df)
    if df.height == 0 or not names:
        summary = pd.DataFrame(columns=_numeric_summary_columns(percentiles))
    else:
        rows = {name: _numeric_statistics(df[name], percentiles) for name in names}
        summary = pd.DataFrame.from_dict(rows, orient="index", dtype="float64")
        summary = summary.astype({"n_zeros": "int64", "n_unique": "int64", "n_outliers": "int64"})
    display(_display_form(summary).astype({"count": "int64"}))
    return summary


def _numeric_statistics(column: pl.Series, percentiles: list[float]) -> dict:
    """One numeric column's row of the numeric summary, ignoring null and NaN.

    Returns a dict from table column name to value, in table order: count,
    mean, std, min, the percentiles (sorted and labelled as ``describe``
    does, e.g. '25%'), max, n_zeros, n_unique, skew, n_outliers. Statistics
    that do not exist (the mean of no values, the std of one value) are None.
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
    statistics["skew"] = _skew(values)
    statistics["n_outliers"] = _count_outliers(values)
    return statistics


def _skew(values: pl.Series) -> float | None:
    """The sample skewness of values (no missing), as pandas ``skew`` gives it.

    None with fewer than three values. 0 for a single distinct value, as in
    pandas, where polars gives NaN.
    """
    if values.len() < 3:
        return None
    if values.n_unique() == 1:
        return 0.0
    return values.skew(bias=False)


def _count_outliers(values: pl.Series) -> int:
    """Count the values (no missing) more than 1.5 interquartile ranges below the first quartile or above the third."""
    if values.len() == 0:
        return 0
    q1 = values.quantile(0.25, interpolation="linear")
    q3 = values.quantile(0.75, interpolation="linear")
    spread = q3 - q1
    return ((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum()


def _percentile_labels(percentiles: list[float]) -> list[str]:
    """The percentiles labelled as pandas ``describe`` labels them, in sorted order (e.g. '25%')."""
    return [name for name in _numeric_summary_columns(percentiles) if name.endswith("%")]


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as pandas ``describe`` does."""
    describe_names = pd.DataFrame({"x": [0.0]}).describe(percentiles=percentiles).index
    if 0.5 not in percentiles:
        # pandas 2 describe always adds the median; show only the requested percentiles.
        describe_names = describe_names.drop("50%")
    return list(describe_names) + ["n_zeros", "n_unique", "skew", "n_outliers"]


def level_counts(df: pl.DataFrame, columns: list[str] | None = None, top_n: int = 10) -> pd.DataFrame:
    """Display and return the counts and percents of each column's levels, as a pandas DataFrame.

    Every column of every dtype (categorical, numeric, datetime), in column
    order, or only the named ``columns``, in the order given. A column that
    is not in df raises a ValueError naming it.

    A column's levels, in the order shown:

    - its ``top_n`` most frequent non-missing values, most frequent first;
      ties go to the value that sorts first as text, as in the other
      summaries;
    - then ``(other)``, all its other values together, if there are any;
    - then ``(missing)``, if it has missing values, even when there are
      fewer of them than of the top values.

    Levels are text (``"3"``, ``"True"``, ``"2024-01-01 00:00:00"``), so the
    values of different columns can share one ``level`` column; -0.0 is
    shown as 0.0, one level with it. As in pandas, null and NaN both count
    as missing, an integer column with missing values is shown as floats
    (``"1.0"``), and a date is shown as a datetime at midnight
    (``"2024-01-01 00:00:00"``), as pandas reads dates.

    The table is long, one row per column and level, with a plain 0..n
    index: ``column``, ``level``, ``n`` (the rows at the level) and ``pct``
    (``n`` as a percent, 0 to 100, of all rows), so each column's ``pct``
    adds up to 100. An all-missing column has one level, ``(missing)``.
    With no rows, or no columns, the table is empty but has those columns.

    Displays the table rounded to 3 decimals (no index column is added);
    returns it at full precision.
    """
    if columns is None:
        columns = df.columns
    _check_columns_exist(df, columns)
    # Store values as pandas would, so both packages show the same level text.
    df = _missing_values_as_in_pandas(df).with_columns(cs.date().cast(pl.Datetime))
    rows = []
    for name in columns:
        rows += _levels_of_column(df[name], top_n, df.height)
    table = pd.DataFrame(rows, columns=["column", "level", "n", "pct"])
    table = table.astype({"column": "object", "level": "object", "n": "int64", "pct": "float64"})
    display(_display_form(table))
    return table


def _levels_of_column(column: pl.Series, top_n: int, n_rows: int) -> list[tuple]:
    """One column's (column, level, n, pct) rows of the level_counts table, in level order.

    The rows are named by column.name; its NaNs are already null. n_rows is
    the number of rows of the whole table, which pct is a percent of. See
    level_counts for the levels.
    """
    name = column.name
    column = _zero_without_sign(column)
    top = _top_counts(column, top_n)
    levels = [(str(value), count) for value, count in top.iter_rows()]
    n_missing = column.null_count()
    n_other = column.len() - n_missing - top["count"].sum()
    if n_other > 0:
        levels.append((OTHER, n_other))
    if n_missing > 0:
        levels.append((MISSING, n_missing))
    return [(name, level, n, n / n_rows * 100) for level, n in levels]


def cross_table(
    df: pl.DataFrame,
    row: str,
    column: str,
    percent: str | None = "row",
    top_n: int = 10,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Display and return the cross table of two columns, as a pandas DataFrame: one cell per pair of their levels.

    ``row`` and ``column`` name two different categorical (string,
    category, boolean) or numeric (integer, float) columns. Their levels
    follow the rules of target_rate_table, shown as text: a categorical
    column's ``top_n`` most frequent values (ties go to the value that
    sorts first as text), then ``(other)``; a numeric column's values in
    value order, or, with more than ``n_buckets`` distinct values, its
    equal-frequency buckets (as ``pd.qcut`` makes them), such as
    ``(22.0, 28.0]``; then ``(missing)``. As in pandas, null and NaN both
    count as missing, and an integer column with missing values is shown
    as floats (``"1.0"``). An unknown column, a date column, the same
    column given twice or an unknown ``percent`` raises a ValueError.

    The table is indexed by the row levels, the index named after ``row``.
    Its first column, ``n``, counts the rows at each row level; then comes
    one column per level of ``column``, in level order. Each cell is, by
    ``percent``:

    - ``"row"`` (the default): the percent (0 to 100) of its row's rows,
      so each row adds up to 100;
    - ``"column"``: the percent of its column level's rows, so each
      column adds up to 100;
    - ``"all"``: the percent of all rows, so the whole table adds up to 100;
    - ``None``: the count of rows.

    A pair of levels with no rows is 0, even in a row or column with no
    rows at all (an empty bucket). With no rows the table is empty, with
    only ``n``.

    Displays the table with the row levels as a plain column (named after
    ``row``), rounded to 3 decimals; returns it indexed, at full precision.
    """
    crossable = _categorical_columns(df) + _numeric_columns(df)
    _check_columns(df, [row, column], crossable, "categorical or numeric")
    if row == column:
        raise ValueError(f"Column {row!r} cannot be crossed with itself.")
    if percent not in ("row", "column", "all", None):
        raise ValueError(f"percent must be 'row', 'column', 'all' or None, not {percent!r}.")
    # Store missing values as pandas would, so both packages show the same levels.
    df = _missing_values_as_in_pandas(df)
    row_levels, row_order = _column_levels(df, row, top_n, n_buckets)
    column_levels, column_order = _column_levels(df, column, top_n, n_buckets)
    counts = _pair_counts(row_levels, column_levels, row_order, column_order)
    counts.index.name = row
    # Summed as int64, so that n stays a count when there are no column levels.
    n = counts.sum(axis=1).astype("int64").rename("n")
    if percent == "row":
        cells = counts.div(n, axis=0) * 100
    elif percent == "column":
        cells = counts / counts.sum(axis=0) * 100
    elif percent == "all":
        cells = counts / n.sum() * 100
    else:
        cells = counts
    # A row or column level with no rows gives 0 / 0; its pairs have no rows, so 0.
    table = pd.concat([n.to_frame(), cells.fillna(0)], axis=1)
    display(_display_form(table))
    return table


def _pair_counts(
    row_levels: pl.Series, column_levels: pl.Series, row_order: list[str], column_order: list[str]
) -> pd.DataFrame:
    """Count the rows at each pair of levels: one row per level of row_order, one column per level of column_order.

    row_levels and column_levels hold each row's level of the two columns,
    in the same row order. Counted in polars; returned as a pandas
    DataFrame. A pair of levels with no rows gets 0.
    """
    pairs = pl.DataFrame({"row": row_levels, "column": column_levels})
    counted = pairs.group_by("row", "column").len()
    pair_index = pd.MultiIndex.from_arrays([counted["row"].to_list(), counted["column"].to_list()])
    counts = pd.Series(counted["len"].to_numpy(), index=pair_index).unstack(fill_value=0)
    counts = counts.reindex(index=row_order, columns=column_order, fill_value=0)
    counts.columns.name = None
    return counts.astype("int64")


def similar_levels(df: pl.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Display and return the levels of categorical columns that are the same thing written differently.

    The table is a pandas DataFrame. Every categorical column (string, category, boolean), in column order,
    or only the named ``columns``, in the order given. A named column that
    is not in df, or is not categorical, raises a ValueError naming it.

    A level's shared form is its text lowercased, with every run of
    characters that are not letters or digits made one space, and spaces at
    the ends removed: "Web Search", "web-search" and "WEB_SEARCH " all have
    the shared form "web search", but "E-mail" ("e mail") and "email" do
    not. Only levels whose shared form is shared with another level of the
    same column are listed. Missing values are not a level here.

    The table is long, one row per level, with a plain 0..n index:
    ``column``, ``shared_form``, ``level`` (the value as text, as pandas
    writes it, so a boolean reads "True") and ``n`` (the rows at the level).
    Within a column, the groups of levels that share a form come by their
    total rows, most first (ties go to the shared form that sorts first as
    text), and within a group the levels come by ``n``, most first (ties go
    to the level that sorts first as text).

    Displays the table, or prints ``No column has similar levels.`` when it
    is empty; returns it either way. df itself is not changed.
    """
    categorical = _categorical_columns(df)
    if columns is None:
        columns = categorical
    _check_columns(df, columns, categorical, "categorical")
    rows = []
    for name in columns:
        rows += _similar_levels_of_column(df[name])
    table = pd.DataFrame(rows, columns=["column", "shared_form", "level", "n"])
    table = table.astype({"column": "object", "shared_form": "object", "level": "object", "n": "int64"})
    if table.empty:
        print("No column has similar levels.")
    else:
        display(table)
    return table


def _similar_levels_of_column(column: pl.Series) -> list[tuple]:
    """One column's (column, shared_form, level, n) rows of the similar_levels table, in order.

    The rows are named by column.name. See similar_levels for the shared
    form, which levels are kept and their order.
    """
    counts = column.drop_nulls().rename("value").value_counts()
    levels = pl.DataFrame(
        {
            # Python's str writes each value as pandas does (True, not polars' "true").
            "level": [str(value) for value in counts["value"].to_list()],
            "n": counts["count"].to_list(),
        },
        schema={"level": pl.String, "n": pl.Int64},
    )
    # Lowercase, make each run of non-letters and non-digits ([\W_]) one space, strip the ends.
    shared_form = pl.col("level").str.to_lowercase().str.replace_all(r"[\W_]+", " ").str.strip_chars(" ")
    levels = (
        levels.with_columns(shared_form=shared_form)
        .with_columns(
            n_levels=pl.len().over("shared_form"),
            group_n=pl.col("n").sum().over("shared_form"),
        )
        .filter(pl.col("n_levels") > 1)
        .sort(["group_n", "shared_form", "n", "level"], descending=[True, False, True, False])
    )
    return [
        (column.name, form, level, n)
        for form, level, n in levels.select("shared_form", "level", "n").iter_rows()
    ]
