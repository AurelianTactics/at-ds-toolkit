"""Row counts and target rates over time, from a date column of a pandas DataFrame."""

import matplotlib.pyplot as plt
import pandas as pd

from ._helpers import (
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _check_target,
    _column_levels,
    _cut_label,
    _numeric_columns,
    _rows_with_known_target,
    _show_and_close,
)

# The pandas code of each period. "W" is pandas' week ending on Sunday, so
# each week starts on a Monday.
PERIOD_CODES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}

# About how many days each period lasts, to size the bars of the row counts.
PERIOD_DAYS = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}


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
    _check_period(period)
    if segment is not None:
        _check_columns(df, [segment], _categorical_columns(df) + _numeric_columns(df), "categorical or numeric")

    dated = df[df[column].notna()]
    n_missing = len(df) - len(dated)
    if n_missing > 0:
        print(f"{n_missing:,} of {len(df):,} rows have a missing {column} and are left out.")
    if segment is None:
        groups, order = pd.Series(0, index=dated.index), ["n"]
    else:
        groups, order = _column_levels(dated, segment, n_segments, n_segments)
    if len(dated) == 0:
        print("No rows to plot.")
        columns = [str(group) for group in order]
        return pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=columns, dtype="int64")

    table = _counts_per_period(dated[column], PERIOD_CODES[period], groups, order)
    # A segment's levels may be its values (see _column_levels); the table shows them as text.
    table.columns = pd.Index([str(group) for group in order])
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", markersize=3, label=_cut_label(name))
    if segment is not None:
        ax.legend(title=segment)
    ax.set_title(f"{column} by {period}")
    ax.set_ylabel("rows")
    _show_and_close(fig)
    return table


def plot_target_rate_over_time(df: pd.DataFrame, target: str, column: str, period: str = "month") -> pd.DataFrame:
    """Draw the target rate and the rows in each period of a date column, and return the table behind it.

    Shows whether the target rate moves with the calendar. ``target`` must
    hold only 0/1 integers or True/False, missing values aside; 1/True is
    the positive class. Anything else raises a ValueError naming the
    target, as in target_rate_table. ``column`` must be a date column (a
    pandas datetime64 dtype, with or without times of day); a column of
    text that looks like dates raises a ValueError saying to parse it
    first, as does any other column. ``period`` is ``"day"``, ``"week"``,
    ``"month"``, ``"quarter"`` or ``"year"``; weeks start on Monday. Any
    other period raises a ValueError. These are the date rules of
    plot_counts_over_time.

    Rows with a missing date and rows with a missing target are left out.
    Each count, of all rows, is printed when there are any, such as
    ``1 of 9 rows have a missing signed_up and are left out.``, then the
    same for the target; a row missing both is in both counts.

    The returned table is indexed by ``period``: the first day of each
    period, at midnight, for every period from the first plotted date's to
    the last's. Its columns are plain numbers:

    - ``n``: the rows in the period
    - ``n_positive``: the rows in the period whose target is the positive class
    - ``target_rate``: ``n_positive / n``, a fraction from 0 to 1

    A period with no rows has ``n`` 0 and a missing ``target_rate``, not a
    rate of 0.

    Draws one 8x6-inch figure of two panels that share the time axis,
    shown and closed straight away. The top panel, titled ``<target> rate
    by <period> of <column>``, draws the target rate as a line, with a gap
    at each period with no rows, and the baseline as a dashed line across
    it: the target rate of all rows with a known target, those with a
    missing date included, as in target_rate_table's ``(all rows)`` row.
    The bottom panel draws ``n`` as bars, so that a period with few rows is
    not read into. The table is returned but not displayed. With no rows
    to plot (an empty frame, or no row with both a date and a target),
    prints ``No rows to plot.``, draws nothing and returns the empty table.
    """
    _check_target(df, target)
    _check_date_column(df, column)
    _check_period(period)

    for name in [column, target]:
        n_missing = df[name].isna().sum()
        if n_missing > 0:
            print(f"{n_missing:,} of {len(df):,} rows have a missing {name} and are left out.")
    known = _rows_with_known_target(df, target)
    plotted = known[known[column].notna()]
    if len(plotted) == 0:
        print("No rows to plot.")
        empty = pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=["n", "n_positive", "target_rate"])
        return empty.astype({"n": "int64", "n_positive": "int64", "target_rate": "float64"})

    counts = _counts_per_period(plotted[column], PERIOD_CODES[period], plotted[target], [0, 1])
    table = pd.DataFrame({"n": counts[0] + counts[1], "n_positive": counts[1]})
    table["target_rate"] = table["n_positive"] / table["n"]
    baseline = known[target].mean()
    _draw_target_rate_over_time(table, baseline, f"{target} rate by {period} of {column}", period)
    return table


def _draw_target_rate_over_time(table: pd.DataFrame, baseline: float, title: str, period: str) -> None:
    """Draw table's target_rate as a line over a dashed baseline, above its n as bars, then show and close the figure.

    The two panels share the time axis. A period whose target rate is
    missing is a gap in the line. Each bar is as wide as most of its period.
    """
    fig, (rate_ax, rows_ax) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2, 1])
    rate_ax.plot(table.index, table["target_rate"], marker="o", markersize=3, label="target rate")
    rate_ax.axhline(baseline, color="grey", linestyle="--", label="baseline")
    rate_ax.legend()
    rate_ax.set_title(title)
    rate_ax.set_ylabel("target rate")
    rows_ax.bar(table.index, table["n"], width=0.8 * PERIOD_DAYS[period])
    rows_ax.set_ylabel("rows")
    _show_and_close(fig)


def _check_period(period: str) -> None:
    """Raise a ValueError unless period is one of the periods of PERIOD_CODES.

    These are day, week, month, quarter and year. The error names the
    period and lists the ones allowed.
    """
    if period not in PERIOD_CODES:
        raise ValueError(f"Period {period!r} is not one of {', '.join(PERIOD_CODES)}.")


def _check_date_column(df: pd.DataFrame, column: str) -> None:
    """Raise a ValueError unless column is a column of df that holds dates (a datetime64 dtype).

    Text that looks like dates is never guessed at: the error says to parse
    it first.
    """
    _check_columns_exist(df, [column])
    if not pd.api.types.is_datetime64_any_dtype(df[column]):
        raise ValueError(
            f"Column {column!r} is not a date column; parse it into dates first, such as with pd.to_datetime."
        )


def _counts_per_period(dates: pd.Series, period_code: str, groups: pd.Series, order: list) -> pd.DataFrame:
    """Count the rows of each group in each period of dates.

    dates holds no missing values; groups holds each row's group, as its
    place in order (as _column_levels makes them), with the same index, and
    order lists the groups. Returns one row per period from the first to
    the last, indexed by its first day (``period``), and one column per
    group of order; a period or group with no rows gets 0.
    """
    periods = dates.dt.to_period(period_code)
    all_periods = pd.period_range(periods.min(), periods.max(), freq=period_code)
    table = pd.crosstab(periods, groups).reindex(index=all_periods, columns=range(len(order)), fill_value=0)
    table.index = pd.DatetimeIndex(all_periods.start_time, freq=None, name="period")
    table.columns = pd.Index(order)
    return table.astype("int64")
