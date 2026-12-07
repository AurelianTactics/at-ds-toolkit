"""Missing values of a polars DataFrame: per column, and pairs of columns missing together."""

import math

import pandas as pd
import polars as pl
from IPython.display import display

from ._helpers import _display_form, _n_missing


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

    Displays the table with its index as columns (a ``column`` column),
    rounded to 3 decimals; returns it indexed, at full precision, as a
    pandas DataFrame shaped like the pandas module's result. When nothing
    is missing, or ``df`` has no rows, the table is empty but has the same
    columns.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    n_missing = pd.Series({name: _n_missing(df[name]) for name in df.columns}, dtype="int64")
    summary = pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / df.height})
    summary = summary[summary["n_missing"] > 0]
    summary = summary.sort_values("n_missing", ascending=False, kind="stable")
    display(_display_form(summary))
    return summary


def top_missing_together(
    df: pl.DataFrame, n: int = 10, na_values: list | None = None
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

    Missing means null or NaN (both are counted, as in pandas), plus any
    sentinel listed in ``na_values``, as in ``missing_summary``. Columns
    with no missing values, or with every value missing, are left out.
    With fewer than two columns left the table is empty but has the usual
    columns.

    Displays the table rounded to 3 decimals; returns it at full precision,
    as a pandas DataFrame. Its index is a plain 0..n, so no index column is
    added.
    """
    if na_values is not None:
        df = _sentinels_to_missing(df, na_values)
    n_rows = df.height
    is_missing = {name: _is_missing(df[name]) for name in df.columns}
    n_missing = {name: int(is_missing[name].sum()) for name in df.columns}
    names = [name for name in df.columns if 0 < n_missing[name] < n_rows]
    rows = []
    for i, column_a in enumerate(names):
        for column_b in names[i + 1 :]:
            n_both = int((is_missing[column_a] & is_missing[column_b]).sum())
            correlation = _missing_correlation(n_rows, n_missing[column_a], n_missing[column_b], n_both)
            rows.append((column_a, column_b, correlation, n_both))
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation", "n_both_missing"])
    pairs = pairs.astype({"correlation": "float64", "n_both_missing": "int64"})
    ranked = pairs.sort_values("correlation", key=abs, ascending=False, kind="stable")
    ranked = ranked.head(n).reset_index(drop=True)
    display(_display_form(ranked))
    return ranked


def _is_missing(column: pl.Series) -> pl.Series:
    """True where a value is missing: null, or NaN in a float column (as in pandas)."""
    if column.dtype.is_float():
        return column.is_null() | column.is_nan()
    return column.is_null()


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
