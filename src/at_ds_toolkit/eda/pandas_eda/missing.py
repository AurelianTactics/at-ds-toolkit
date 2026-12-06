"""Missing summary of a pandas DataFrame."""

import pandas as pd
from IPython.display import display

from ._helpers import _display_form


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

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision. When
    nothing is missing, or ``df`` has no rows, the table is empty but has
    the same columns.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    n_missing = df.isna().sum()
    summary = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / len(df)})
    summary = summary[summary["n_missing"] > 0]
    summary = summary.sort_values("n_missing", ascending=False, kind="stable")
    display(_display_form(summary))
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
