"""EDA functions for pandas DataFrames.

Mirrored by polars_eda.py: same function names, same arguments (see ADR 0001).
"""

import pandas as pd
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
