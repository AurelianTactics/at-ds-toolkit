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
