"""Row counts over time, from a date column of a pandas DataFrame."""

import matplotlib.pyplot as plt
import pandas as pd

from ._helpers import (
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _column_levels,
    _cut_label,
    _numeric_columns,
    _show_and_close,
)

# The pandas period frequency of each period. "W" is pandas' week ending on
# Sunday, so each week starts on a Monday.
PERIOD_FREQUENCIES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


def plot_counts_over_time(
    df: pd.DataFrame,
    column: str,
    period: str = "month",
    segment: str | None = None,
    n_segments: int = 5,
) -> pd.DataFrame:
    """Draw the number of rows in each period of a date column, and return the table behind it.

    Shows gaps, spikes and trends in when rows were recorded. ``column``
    must be a date column (a pandas datetime64 dtype, with or without
    times of day); a column of text that looks like dates raises a
    ValueError saying to parse it first, as does any other column.
    ``period`` is ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or
    ``"year"``; weeks start on Monday. Any other period raises a ValueError.

    Rows with a missing date are left out; when there are any, a line such
    as ``1 of 8 rows have a missing signup_date and are left out.`` is
    printed.

    The returned table is indexed by ``period``: the first day of each
    period, at midnight, for every period from the first date's to the last
    date's, so a period with no rows is there with a count of 0. Without a
    ``segment`` it has one column, ``n``, the rows in each period. With a
    ``segment`` it has one column per segment, in order, holding the rows
    of that segment in each period. The segments are formed as in
    target_rate_by_segment, from the rows with a date: a categorical
    segment's ``n_segments`` most frequent values, then ``(other)``; a
    numeric segment's values, or its ``n_segments`` equal-frequency buckets;
    then ``(missing)``. A segment that is not a column, or is not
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
    if period not in PERIOD_FREQUENCIES:
        raise ValueError(f"Period {period!r} is not one of {', '.join(PERIOD_FREQUENCIES)}.")
    if segment is not None:
        _check_columns(df, [segment], _categorical_columns(df) + _numeric_columns(df), "categorical or numeric")

    dated = df[df[column].notna()]
    n_missing = len(df) - len(dated)
    if n_missing > 0:
        print(f"{n_missing:,} of {len(df):,} rows have a missing {column} and are left out.")
    if segment is None:
        groups, order = pd.Series("n", index=dated.index), ["n"]
    else:
        groups, order = _column_levels(dated, segment, n_segments, n_segments)
    if len(dated) == 0:
        print("No rows to plot.")
        return pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=order, dtype="int64")

    table = _counts_per_period(dated[column], PERIOD_FREQUENCIES[period], groups, order)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", markersize=3, label=_cut_label(name))
    if segment is not None:
        ax.legend(title=segment)
    ax.set_title(f"{column} by {period}")
    ax.set_ylabel("rows")
    _show_and_close(fig)
    return table


def _check_date_column(df: pd.DataFrame, column: str) -> None:
    """Raise a ValueError unless column is a column of df that holds dates (a datetime64 dtype).

    Text that looks like dates is never guessed at: the error says to parse
    it first.
    """
    _check_columns_exist(df, [column])
    if not pd.api.types.is_datetime64_any_dtype(df[column]):
        raise ValueError(
            f"Column {column!r} is not a date column; parse it into dates first, "
            "such as with pd.to_datetime."
        )


def _counts_per_period(
    dates: pd.Series, frequency: str, groups: pd.Series, order: list[str]
) -> pd.DataFrame:
    """Count the rows of each group in each period of dates.

    dates holds no missing values; groups holds each row's group, with the
    same index, and order lists the groups. Returns one row per period from
    the first to the last, indexed by its first day (``period``), and one
    column per group of order; a period or group with no rows gets 0.
    """
    periods = dates.dt.to_period(frequency)
    all_periods = pd.period_range(periods.min(), periods.max(), freq=frequency)
    table = pd.crosstab(periods, groups).reindex(index=all_periods, columns=order, fill_value=0)
    table.index = pd.DatetimeIndex(all_periods.start_time, freq=None, name="period")
    table.columns = pd.Index(order)
    return table.astype("int64")
