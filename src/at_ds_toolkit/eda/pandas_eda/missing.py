"""Missing values of a pandas DataFrame: per column, and pairs of columns missing together."""

import math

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


def top_missing_together(
    df: pd.DataFrame, n: int = 10, na_values: list | None = None
) -> pd.DataFrame:
    """Display and return the pairs of columns most often missing in the same rows.

    Up to ``n`` rows with ``column_a``, ``column_b``, ``correlation`` and
    ``n_both_missing``, ordered by absolute correlation, strongest first,
    so a strong negative value (one column filled when the other is not)
    is shown too (ties keep dataset order). Each pair appears once, with
    ``column_a`` the column that comes first in ``df``.

    ``correlation`` is the Pearson correlation of the two columns'
    missing-or-not values (1 for missing, 0 for present) over all rows.
    ``n_both_missing`` is the number of rows where both are missing.

    Missing means null, NaN or NaT, plus any sentinel listed in
    ``na_values``, as in ``missing_summary``. Columns with no missing
    values, or with every value missing, are left out. With fewer than two
    columns left the table is empty but has the usual columns.

    Displays the table rounded to 3 decimals; returns it at full precision.
    Its index is a plain 0..n, so no index column is added.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    is_missing = df.isna()
    n_rows = len(df)
    n_missing = is_missing.sum()
    names = [name for name in df.columns if 0 < n_missing[name] < n_rows]
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            n_both = int((is_missing[column_a] & is_missing[column_b]).sum())
            correlation = _missing_correlation(
                n_rows, int(n_missing[column_a]), int(n_missing[column_b]), n_both
            )
            rows.append((column_a, column_b, correlation, n_both))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation", "n_both_missing"])
    pairs = pairs.astype({"correlation": "float64", "n_both_missing": "int64"})
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    display(_display_form(ranked))
    return ranked


def _missing_correlation(n_rows: int, n_a: int, n_b: int, n_both: int) -> float:
    """The Pearson correlation of two missing-or-not columns, from their counts.

    For two columns of 0s and 1s, Pearson's formula comes down to
    (n_rows * n_both - n_a * n_b) / sqrt(n_a * (n_rows - n_a) * n_b * (n_rows - n_b)),
    where n_a and n_b count each column's missing values and n_both the
    rows where both are missing. Working from whole-number counts gives the
    same value in both packages, so pairs that tie stay tied, and two
    columns missing in exactly the same rows give exactly 1.
    """
    spread = math.sqrt(n_a * (n_rows - n_a) * n_b * (n_rows - n_b))
    return (n_rows * n_both - n_a * n_b) / spread


def _sentinels_to_missing(df: pd.DataFrame, na_values: list) -> pd.DataFrame:
    """Return a copy of df with every sentinel in na_values replaced by NaN.

    Boolean columns are left alone: a sentinel such as ``True`` or ``1``
    never turns a boolean value into missing. A category column (as
    downcast makes) is read as its plain values first, since pandas
    deprecates replacing values in a category.
    """
    df = df.copy()
    for name in df.columns:
        column = df[name]
        if isinstance(column.dtype, pd.CategoricalDtype):
            column = column.astype(object)
        if not pd.api.types.is_bool_dtype(column):
            df[name] = column.replace(na_values, float("nan"))
    return df
