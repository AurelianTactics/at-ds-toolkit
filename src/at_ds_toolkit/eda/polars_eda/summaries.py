"""Categorical and numeric summaries of a polars DataFrame, returned as pandas DataFrames."""

import pandas as pd
import polars as pl
from IPython.display import display

from ._helpers import _categorical_columns, _display_form, _numeric_columns, _top_counts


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
