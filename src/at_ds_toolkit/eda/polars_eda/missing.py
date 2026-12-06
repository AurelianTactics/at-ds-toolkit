"""Missing summary of a polars DataFrame."""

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
