"""The date columns of a polars DataFrame: summary, counts and target rates over time, calendar counts, days between."""

import math

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl

from ._helpers import (
    MISSING,
    _categorical_columns,
    _check_columns,
    _check_columns_exist,
    _check_target,
    _column_levels,
    _cut_label,
    _display_form,
    _missing_values_as_in_pandas,
    _numeric_columns,
    _rows_with_known_target,
    _show_and_close,
    _show_whole,
)

# The levels of calendar_counts' day of week and month parts, in order.
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip

# The polars code of each period. polars starts a "1w" week on Monday.
PERIOD_CODES = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}

# About how many days each period lasts, to size the bars of the row counts.
PERIOD_DAYS = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}

# The columns of the date summary, in order, with their pandas dtypes.
DATE_SUMMARY_DTYPES = {
    "count": "int64",
    "pct_missing": "float64",
    "min": "datetime64[ns]",
    "25%": "datetime64[ns]",
    "50%": "datetime64[ns]",
    "75%": "datetime64[ns]",
    "max": "datetime64[ns]",
    "mean": "datetime64[ns]",
    "span_days": "float64",
    "n_days": "int64",
    "has_times": "bool",
}


def date_summary(df: pl.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Display and return the date summary of a dataset, one row per date column, as a pandas DataFrame.

    Confirms the dates before anything else is read. ``columns=None`` takes
    every date column (polars ``Date`` or ``Datetime``); otherwise the
    columns named, each of which must be a date column: a column that is
    not in df, or a column of text that looks like dates, raises a
    ValueError naming it, as in plot_counts_over_time. Every row is used,
    never a sample.

    The table is indexed by column name, with these columns:

    - ``count``: the non-missing values
    - ``pct_missing``: the missing values as a percent of all rows (0 to 100)
    - ``min``, ``25%``, ``50%``, ``75%``, ``max`` and ``mean``: as pandas
      ``describe`` gives them for dates, percentiles by linear
      interpolation, as pandas datetimes
    - ``span_days``: the days from ``min`` to ``max``, with a fraction of a
      day when the dates have times of day
    - ``n_days``: the distinct calendar days
    - ``has_times``: True when any value has a time of day other than midnight

    The mean and the percentiles are worked out to the second, so that the
    pandas and polars versions agree: each date is cut to its second, and
    the mean and each percentile are rounded down to the second. ``min``
    and ``max`` are the dates as they are (a ``Date`` at midnight).

    A column with a time zone is read in that time zone: its dates and
    times as they are written there, given in the table with no time zone.
    ``n_days`` and ``has_times`` count its own calendar days and midnights,
    as calendar_counts does.

    A column with no dates has a ``count`` of 0, an ``n_days`` of 0,
    ``has_times`` False, and every other statistic missing (``pct_missing``
    is 100). With no rows, ``pct_missing`` is missing too. With no date
    columns the table is empty but has its usual columns.

    Displays the table whole, with its index as columns (a ``column``
    column) and floats rounded to 3 decimals; returns it indexed, at full
    precision.
    """
    names = _date_columns_to_use(df, columns)
    rows = [_date_statistics(df[name]) for name in names]
    summary = pd.DataFrame(rows, index=pd.Index(names, dtype="object"), columns=[*DATE_SUMMARY_DTYPES])
    summary = summary.astype(DATE_SUMMARY_DTYPES)
    _show_whole(_display_form(summary))
    return summary


def _date_columns_to_use(df: pl.DataFrame, columns: list[str] | None) -> list[str]:
    """Name the date columns to use: every Date or Datetime column of df when columns is None, else columns.

    Each named column is checked by _check_date_column, so a column that is
    not in df, or not a date column, raises a ValueError naming it.
    """
    if columns is None:
        return [name for name in df.columns if _is_date_column(df, name)]
    for name in columns:
        _check_date_column(df, name)
    return list(columns)


def _date_statistics(column: pl.Series) -> dict:
    """One date column's row of the date summary: each statistic, keyed by its column of the summary.

    A Date column is taken as datetimes at midnight. The mean and the
    percentiles are worked out on the dates cut to whole seconds since 1970,
    and rounded down to the second (see date_summary). A statistic that does
    not exist, such as the mean of no dates, is None.
    """
    dates = column.drop_nulls()
    if isinstance(dates.dtype, pl.Datetime) and dates.dtype.time_zone is not None:
        dates = dates.dt.replace_time_zone(None)  # the dates and times as written in its time zone
    dates = dates.cast(pl.Datetime("us"))
    pct_missing = 100 * (column.len() - dates.len()) / column.len() if column.len() > 0 else None
    if dates.len() == 0:
        return {
            "count": 0, "pct_missing": pct_missing,
            "min": None, "25%": None, "50%": None, "75%": None, "max": None, "mean": None,
            "span_days": None, "n_days": 0, "has_times": False,
        }  # fmt: skip
    seconds = dates.dt.truncate("1s").dt.epoch("s")
    first, last = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
    days = dates.dt.truncate("1d")
    return {
        "count": dates.len(),
        "pct_missing": pct_missing,
        "min": first,
        # pd.Timestamp(n, unit="s") is the date and time n seconds after midnight on 1 January 1970.
        "25%": pd.Timestamp(math.floor(seconds.quantile(0.25, interpolation="linear")), unit="s"),
        "50%": pd.Timestamp(math.floor(seconds.quantile(0.5, interpolation="linear")), unit="s"),
        "75%": pd.Timestamp(math.floor(seconds.quantile(0.75, interpolation="linear")), unit="s"),
        "max": last,
        "mean": pd.Timestamp(seconds.sum() // seconds.len(), unit="s"),
        "span_days": (last - first) / pd.Timedelta(days=1),
        "n_days": days.n_unique(),
        "has_times": bool((dates != days).any()),
    }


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
    _check_period(period)
    if segment is not None:
        _check_columns(df, [segment], _categorical_columns(df) + _numeric_columns(df), "categorical or numeric")

    dated = _missing_values_as_in_pandas(df).filter(pl.col(column).is_not_null())
    _print_rows_left_out(df.height - dated.height, df.height, column)
    if segment is None:
        groups, order = pl.Series(["n"] * dated.height, dtype=pl.String), ["n"]
    else:
        groups, order = _column_levels(dated, segment, n_segments, n_segments)
    if dated.height == 0:
        print("No rows to plot.")
        return pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=order, dtype="int64")

    table = _counts_per_period(dated[column], PERIOD_CODES[period], groups, order)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", markersize=3, label=_cut_label(name))
    if segment is not None:
        ax.legend(title=segment)
    ax.set_title(f"{column} by {period}")
    ax.set_ylabel("rows")
    _show_and_close(fig)
    return table


def plot_target_rate_over_time(df: pl.DataFrame, target: str, column: str, period: str = "month") -> pd.DataFrame:
    """Draw the target rate and the rows in each period of a date column, and return the table behind it as a pandas DataFrame.

    Shows whether the target rate moves with the calendar. ``target`` must
    hold only 0/1 integers or True/False, missing values aside; 1/True is
    the positive class. Anything else raises a ValueError naming the
    target, as in target_rate_table. As in pandas, null and NaN both count
    as missing. ``column`` must be a date column (polars ``Date`` or
    ``Datetime``); a column of text that looks like dates raises a
    ValueError saying to parse it first, as does any other column.
    ``period`` is ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or
    ``"year"``; weeks start on Monday. Any other period raises a
    ValueError. These are the date rules of plot_counts_over_time. Every
    row is counted, never a sample.

    Rows with a missing date and rows with a missing target are left out.
    Each count, of all rows, is printed when there are any, such as
    ``1 of 9 rows have a missing signed_up and are left out.``, then the
    same for the target; a row missing both is in both counts.

    The returned pandas table is indexed by ``period``: the first day of
    each period, as a pandas datetime at midnight, for every period from
    the first plotted date's to the last's. Its columns are plain numbers:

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
    df = _missing_values_as_in_pandas(df)
    _check_target(df, target)
    _check_date_column(df, column)
    _check_period(period)

    for name in [column, target]:
        _print_rows_left_out(df[name].null_count(), df.height, name)
    known = _rows_with_known_target(df, target)
    plotted = known.filter(pl.col(column).is_not_null())
    if plotted.height == 0:
        print("No rows to plot.")
        empty = pd.DataFrame(index=pd.DatetimeIndex([], name="period"), columns=["n", "n_positive", "target_rate"])
        return empty.astype({"n": "int64", "n_positive": "int64", "target_rate": "float64"})

    counts = _counts_per_period(plotted[column], PERIOD_CODES[period], plotted[target], [0, 1])
    table = pd.DataFrame({"n": counts[0] + counts[1], "n_positive": counts[1]})
    table["target_rate"] = table["n_positive"] / table["n"]
    baseline = known[target].mean()
    _draw_target_rate_over_time(table, baseline, f"{target} rate by {period} of {column}", period)
    return table


def calendar_counts(df: pl.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Display and return the rows of each date column by day of the week, by month of the year and by year, as a pandas DataFrame.

    Shows weekday patterns, seasons and how the data is spread over the
    years. Every date column (polars ``Date`` or ``Datetime``), in column
    order, or only the named ``columns``, in the order given. A named column
    that is not in df, or is not a date column, raises a ValueError naming
    it; a column of text that looks like dates is never guessed at. Every
    row is counted, never a sample.

    The table is long, with a plain 0..n index: ``column``, ``part``,
    ``level``, ``n`` (the rows at the level) and ``pct`` (``n`` as a
    percent, 0 to 100, of the column's rows that have a date). Each
    column's parts come in this order, every level listed, with an ``n`` of
    0 where it has no rows:

    - ``day of week``: ``Monday`` to ``Sunday``
    - ``month``: ``January`` to ``December``
    - ``year``: every year from the first date's to the last date's, as text
      (``"2024"``)

    So each part of each column has a ``pct`` that adds up to 100.

    Rows with a missing date are left out; for each column that has any, a
    line such as ``1 of 5 rows have a missing visited and are left out.``
    is printed. A column with no dates at all has no rows in the table,
    and a line such as ``renewed has no dates, so it has no rows in the
    table.`` is printed. With no date columns, the table is empty but has
    those columns.

    Displays the table whole, rounded to 3 decimals (no index column is
    added); returns it at full precision.
    """
    rows = []
    for name in _date_columns_to_use(df, columns):
        rows += _calendar_rows(df[name])
    table = pd.DataFrame(rows, columns=["column", "part", "level", "n", "pct"])
    table = table.astype({"column": "object", "part": "object", "level": "object", "n": "int64", "pct": "float64"})
    _show_whole(_display_form(table))
    return table


def _calendar_rows(column: pl.Series) -> list[tuple]:
    """One date column's (column, part, level, n, pct) rows of the calendar_counts table, in part and level order.

    The rows are named by column.name. Prints how many rows have a missing
    date, when there are any, and says so when the column has no dates at
    all, which gives no rows. See calendar_counts for the parts and levels.
    """
    name = column.name
    dates = column.drop_nulls()
    _print_rows_left_out(column.len() - dates.len(), column.len(), name)
    if dates.len() == 0:
        print(f"{name} has no dates, so it has no rows in the table.")
        return []
    years = list(range(dates.dt.year().min(), dates.dt.year().max() + 1))
    return [
        # polars numbers the days of the week from Monday, 1, to Sunday, 7.
        *_part_rows(name, "day of week", dates.dt.weekday(), list(range(1, 8)), DAYS),
        *_part_rows(name, "month", dates.dt.month(), list(range(1, 13)), MONTHS),
        *_part_rows(name, "year", dates.dt.year(), years, [str(year) for year in years]),
    ]


def _part_rows(name: str, part: str, values: pl.Series, codes: list[int], levels: list[str]) -> list[tuple]:
    """The (column, part, level, n, pct) rows of one calendar part of one date column.

    values holds the part of each date, as a number (such as 1 for
    January); codes lists the numbers of every level, in order, and levels
    their names. A level with no rows gets an n of 0. pct is a percent of
    all the values.
    """
    counts = dict(values.value_counts().iter_rows())
    n_dates = values.len()
    return [
        (name, part, level, counts.get(code, 0), counts.get(code, 0) / n_dates * 100)
        for code, level in zip(codes, levels)
    ]


def days_between(df: pl.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Display and return how far a second date column is from a first, in fixed buckets of whole days, as a pandas DataFrame.

    Shows how often a row's second date (such as an updated-on date) is
    missing, the same as its first (such as an inserted-on date), or later,
    and by how much. ``first`` and ``second`` must be date columns (polars
    ``Date`` or ``Datetime``; a ``Date`` is at midnight), as in
    plot_counts_over_time; and they must differ. A column that is not in
    df, is not a date column, or is given twice raises a ValueError. Every
    row is counted, never a sample.

    Rows with a missing first date are left out; when there are any, a line
    such as ``2 of 14 rows have a missing created and are left out.`` is
    printed.

    The pandas table has a plain 0..n index and one row per level, every
    level always listed, in this order, with an ``n`` of 0 where it has no
    rows:

    - ``second before first``
    - ``same``: the two values are exactly equal, times of day included
    - by whole days elapsed, the difference rounded down: ``under 1 day``,
      ``1 to 7 days``, ``8 to 30 days``, ``31 to 90 days``,
      ``91 to 365 days``, ``over 365 days``
    - ``(missing)``: the rows whose second date is missing

    Its columns are ``level``, ``n`` (the rows at the level) and ``pct``
    (``n`` as a percent, 0 to 100, of the rows with a first date), so
    ``pct`` adds up to 100. With no row that has a first date, every ``n``
    is 0 and every ``pct`` is missing. Two columns with time zones, the
    same or different, are compared as instants, as in pandas.

    Displays the table whole, rounded to 3 decimals; returns it at full precision.
    """
    _check_date_column(df, first)
    _check_date_column(df, second)
    if first == second:
        raise ValueError(f"Column {first!r} is given as both the first and the second date column.")

    known = df.filter(pl.col(first).is_not_null())
    _print_rows_left_out(df.height - known.height, df.height, first)
    gap = _in_utc(df, second) - _in_utc(df, first)
    # Whole days: total_days rounds toward 0, which is down for the positive gaps it is used on.
    days = gap.dt.total_days()
    zero = pl.duration(days=0)
    # The levels of the table but the last, in order, each with its condition; each bucket of whole
    # days elapsed is named by its first and last day. A row gets the level of the first condition it
    # meets: each when with no otherwise is null where its condition is not met, and coalesce takes
    # the first that is not null. A row whose second date is missing meets none, as a comparison
    # with a missing value is null, so it gets the last level, (missing).
    conditions = {
        "second before first": gap < zero,
        "same": gap == zero,
        "under 1 day": days < 1,
        "1 to 7 days": days <= 7,
        "8 to 30 days": days <= 30,
        "31 to 90 days": days <= 90,
        "91 to 365 days": days <= 365,
        "over 365 days": days > 365,
    }
    level = pl.coalesce([pl.when(met).then(pl.lit(name)) for name, met in conditions.items()] + [pl.lit(MISSING)])
    order = [*conditions, MISSING]
    counts = dict(known.select(level.alias("level"))["level"].value_counts().iter_rows())
    n = [counts.get(name, 0) for name in order]
    table = pd.DataFrame({"level": order, "n": n}).astype({"level": "object", "n": "int64"})
    table["pct"] = 100 * table["n"] / known.height
    _show_whole(_display_form(table))
    return table


def _in_utc(df: pl.DataFrame, column: str) -> pl.Expr:
    """The date column as an expression, moved to UTC when it has a time zone.

    Two Datetime columns in different time zones cannot be subtracted in
    polars; moved to UTC, they can, and the difference is the time between
    them, as pandas gives it.
    """
    dtype = df.schema[column]
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return pl.col(column).dt.convert_time_zone("UTC")
    return pl.col(column)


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


def _check_date_column(df: pl.DataFrame, column: str) -> None:
    """Raise a ValueError unless column is a column of df that holds dates (Date or Datetime).

    Text that looks like dates is never guessed at: the error says to parse
    it first.
    """
    _check_columns_exist(df, [column])
    if not _is_date_column(df, column):
        raise ValueError(
            f"Column {column!r} is not a date column; parse it into dates first, such as with str.to_date."
        )


def _is_date_column(df: pl.DataFrame, column: str) -> bool:
    """Whether the column of df holds dates: Date, or Datetime with or without a time zone."""
    dtype = df.schema[column]
    return dtype == pl.Date or dtype == pl.Datetime


def _print_rows_left_out(n_missing: int, n_rows: int, name: str) -> None:
    """Print that n_missing of n_rows rows have a missing name and are left out, when n_missing is above 0."""
    if n_missing > 0:
        print(f"{n_missing:,} of {n_rows:,} rows have a missing {name} and are left out.")


def _counts_per_period(dates: pl.Series, period_code: str, groups: pl.Series, order: list[str]) -> pd.DataFrame:
    """Count the rows of each group in each period of dates, in polars.

    dates holds no missing values; groups holds each row's group, in the
    same row order, and order lists the groups. Returns a pandas DataFrame
    with one row per period from the first to the last, indexed by its first
    day (``period``), and one column per group of order; a period or group
    with no rows gets 0.
    """
    # A date's period starts on the first day of its period (Monday for a week).
    starts = dates.cast(pl.Date).dt.truncate(period_code)
    all_starts = pl.date_range(starts.min(), starts.max(), interval=period_code, eager=True)
    rows = pl.DataFrame({"period": starts, "group": groups})
    counts = {}
    for group in order:
        in_group = rows.filter(pl.col("group") == group)["period"].value_counts()
        in_group = all_starts.to_frame("period").join(in_group, on="period", how="left", maintain_order="left")
        counts[group] = in_group["count"].fill_null(0).to_numpy()
    index = pd.DatetimeIndex(pd.to_datetime(all_starts.to_list()), name="period")
    return pd.DataFrame(counts, index=index).astype("int64")
