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
    _display_form,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _top_counts,
    _zero_without_sign,
)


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

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision.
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
    display(_display_form(summary))
    return summary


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
        summary = summary.astype({"n_zeros": "int64", "n_unique": "int64"})
    display(_display_form(summary).astype({"count": "int64"}))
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
    _check_columns(df, columns, df.columns, "")  # any column of df will do
    # Store values as pandas would, so both packages show the same level text.
    df = _missing_values_as_in_pandas(df).with_columns(cs.date().cast(pl.Datetime))
    rows = []
    for name in columns:
        rows += _levels_of_column(name, df[name], top_n, df.height)
    table = pd.DataFrame(rows, columns=["column", "level", "n", "pct"])
    table = table.astype({"column": "object", "level": "object", "n": "int64", "pct": "float64"})
    display(_display_form(table))
    return table


def _levels_of_column(name: str, column: pl.Series, top_n: int, n_rows: int) -> list[tuple]:
    """One column's (column, level, n, pct) rows of the level_counts table, in level order.

    name is the column's name, column its values (NaN already null) and
    n_rows the number of rows of the whole table, which pct is a percent
    of. See level_counts for the levels.
    """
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
