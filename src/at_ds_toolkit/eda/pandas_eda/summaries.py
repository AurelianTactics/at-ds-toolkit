"""Categorical and numeric summaries of a pandas DataFrame."""

import pandas as pd
from IPython.display import display

from ._helpers import _categorical_columns, _display_form, _numeric_columns, _top_counts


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

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision.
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
    display(_display_form(summary))
    return summary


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

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals and with ``count`` as a whole number; returns it
    indexed, at full precision.
    """
    if percentiles is None:
        percentiles = [0.25, 0.5, 0.75]
    numeric = df[_numeric_columns(df)]
    if numeric.empty:
        summary = pd.DataFrame(columns=_numeric_summary_columns(percentiles))
    else:
        summary = _describe(numeric, percentiles).T
        summary["n_zeros"] = (numeric == 0).sum()
        summary["n_unique"] = numeric.nunique()
    display(_display_form(summary).astype({"count": "int64"}))
    return summary


def _describe(numeric: pd.DataFrame, percentiles: list[float]) -> pd.DataFrame:
    """pandas ``describe`` of numeric, one row per statistic, with only the requested percentiles."""
    described = numeric.describe(percentiles=percentiles)
    if 0.5 not in percentiles:
        # pandas 2 describe always adds the median; show only the requested percentiles.
        described = described.drop(index="50%")
    return described


def _numeric_summary_columns(percentiles: list[float]) -> list[str]:
    """Column names of a numeric summary, with percentiles labelled as ``describe`` does."""
    describe_names = _describe(pd.DataFrame({"x": [0.0]}), percentiles).index
    return list(describe_names) + ["n_zeros", "n_unique"]
