"""Row counts over time, from a date column of a polars DataFrame."""

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl

from ._helpers import (
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _column_levels,
    _cut_label,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _show_and_close,
)

# The polars interval of each period. polars starts a "1w" week on Monday.
PERIOD_INTERVALS = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}


def plot_counts_over_time(
    df: pl.DataFrame,
    column: str,
    period: str = "month",
    segment: str | None = None,
    n_segments: int = 5,
) -> pd.DataFrame:
    """Draw the number of rows in each period of a date column, and return the table behind it as a pandas DataFrame.

    Shows gaps, spikes and trends in when rows were recorded. ``column``
    must be a date column (polars ``Date`` or ``Datetime``); a column of
    text that looks like dates raises a ValueError saying to parse it
    first, as does any other column. ``period`` is ``"day"``, ``"week"``,
    ``"month"``, ``"quarter"`` or ``"year"``; weeks start on Monday. Any
    other period raises a ValueError. Every row is counted, never a sample.

    Rows with a missing date are left out; when there are any, a line such
    as ``1 of 8 rows have a missing signup_date and are left out.`` is
    printed.

    The returned pandas table is indexed by ``period``: the first day of
    each period, as a pandas datetime at midnight, for every period from
    the first date's to the last date's, so a period with no rows is there
    with a count of 0. Without a ``segment`` it has one column, ``n``, the
    rows in each period. With a ``segment`` it has one column per segment,
    in order, holding the rows of that segment in each period. The segments
    are formed as in target_rate_by_segment, from the rows with a date: a
    categorical segment's ``n_segments`` most frequent values, then
    ``(other)``; a numeric segment's values, or its ``n_segments``
    equal-frequency buckets; then ``(missing)``. As in pandas, null and NaN
    both count as missing, and an integer segment with missing values is
    shown as floats (``"1.0"``). A segment that is not a column, or is not
    categorical or numeric (such as the date column itself or another date
    column), raises a ValueError.

    Draws one 8x4-inch line plot, titled ``<column> by <period>``, with one
    line per column of the table (and a legend of the segments when there
    is a segment), shown and closed straight away. The table is returned
    but not displayed. With no rows to plot (an empty frame, or no dates at
    all), prints ``No rows to plot.``, draws nothing and returns the empty
    table.
    """
    _check_date_column(df, column)
    if period not in PERIOD_INTERVALS:
        raise ValueError(f"Period {period!r} is not one of {', '.join(PERIOD_INTERVALS)}.")
    if segment is not None:
        _check_columns(df, [segment], _categorical_columns(df) + _numeric_columns(df), "categorical or numeric")

    dated = _missing_values_as_in_pandas(df).filter(pl.col(column).is_not_null())
    n_missing = df.height - dated.height
    if n_missing > 0:
        print(f"{n_missing:,} of {df.height:,} rows have a missing {column} and are left out.")
    if segment is None:
        groups, order = pl.Series(["n"] * dated.height, dtype=pl.String), ["n"]
    else:
        groups, order = _column_levels(dated, segment, n_segments, n_segments)
    if dated.height == 0:
        print("No rows to plot.")
        return pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=order, dtype="int64")

    table = _counts_per_period(dated[column], PERIOD_INTERVALS[period], groups, order)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", markersize=3, label=_cut_label(name))
    if segment is not None:
        ax.legend(title=segment)
    ax.set_title(f"{column} by {period}")
    ax.set_ylabel("rows")
    _show_and_close(fig)
    return table


def _check_date_column(df: pl.DataFrame, column: str) -> None:
    """Raise a ValueError unless column is a column of df that holds dates (Date or Datetime).

    Text that looks like dates is never guessed at: the error says to parse
    it first.
    """
    _check_columns_exist(df, [column])
    dtype = df.schema[column]
    if not (dtype == pl.Date or dtype == pl.Datetime):
        raise ValueError(
            f"Column {column!r} is not a date column; parse it into dates first, "
            "such as with str.to_date."
        )


def _counts_per_period(dates: pl.Series, interval: str, groups: pl.Series, order: list[str]) -> pd.DataFrame:
    """Count the rows of each group in each period of dates, in polars.

    dates holds no missing values; groups holds each row's group, in the
    same row order, and order lists the groups. Returns a pandas DataFrame
    with one row per period from the first to the last, indexed by its first
    day (``period``), and one column per group of order; a period or group
    with no rows gets 0.
    """
    # A date's period starts on the first day of its period (Monday for a week).
    starts = dates.cast(pl.Date).dt.truncate(interval)
    all_starts = pl.date_range(starts.min(), starts.max(), interval=interval, eager=True)
    rows = pl.DataFrame({"period": starts, "group": groups})
    counts = {}
    for group in order:
        in_group = rows.filter(pl.col("group") == group)["period"].value_counts()
        in_group = all_starts.to_frame("period").join(in_group, on="period", how="left", maintain_order="left")
        counts[group] = in_group["count"].fill_null(0).to_numpy()
    index = pd.DatetimeIndex(pd.to_datetime(all_starts.to_list()), name="period")
    return pd.DataFrame(counts, index=index).astype("int64")
