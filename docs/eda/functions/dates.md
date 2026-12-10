# `dates`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `date_summary`

```python
date_summary(df, columns=None)
```

Shows (whole, in display form, starting with a `column` column) and returns one row per date column, indexed by column name: every date column by dtype (a date or datetime dtype) when `columns` is None, or else the columns named. A named column that is not in the data, or is not a date column (a column of text raises `ValueError` saying to parse it first), raises `ValueError` naming it.

Its columns, in order: `count` (the non-missing values), `pct_missing` (0 to 100), `min`, `25%`, `50%`, `75%`, `max` and `mean` (as `describe` gives them for dates, percentiles by linear interpolation), `span_days` (the days from `min` to `max`, with a fraction of a day when the dates have times of day), `n_days` (the distinct calendar days) and `has_times` (True when any value has a time of day other than midnight).

The mean and the percentiles are worked out to the second, so that pandas (which holds dates to the nanosecond) and polars (to the microsecond, or the day) agree: each date is cut to its second, and the mean and each percentile are rounded down to the second. `min` and `max` are the dates as they are.

A column with a time zone is read in that time zone: its dates and times as they are written there, given in the table with no time zone. `n_days` and `has_times` count its own calendar days and midnights, as `calendar_counts` does.

A column with no dates has a `count` of 0, an `n_days` of 0, `has_times` False and every other statistic missing. With no date columns the table is empty but has its usual columns.

The polars version uses all rows and returns a pandas DataFrame.

How to read it: [`date_summary` in the reading guide](../guide/dates.md#date_summary).

## `plot_counts_over_time`

```python
plot_counts_over_time(df, column, period="month", segment=None, n_segments=5)
```

Draws one 8×4-inch line plot of the number of rows in each period of the date column `column` (a date or datetime dtype; a column of text raises `ValueError` saying to parse it first), titled `<column> by <period>`, shown and closed straight away. `period` is `"day"`, `"week"` (weeks start on Monday), `"month"`, `"quarter"` or `"year"`.

Rows with a missing date are left out, and their count is printed when there are any.

Returns, without displaying it, a table indexed by `period` (each period's first day), with every period from the first to the last, empty ones counted as 0: one column `n`, or with a `segment`, one column per segment (formed as in `target_rate_by_segment` with `n_segments`, including `(other)` and `(missing)`), drawn as one line each with a legend.

With no rows to plot it prints `No rows to plot.`, draws nothing and returns the empty table.

An unknown column or period, or a `segment` that is not a categorical or numeric column (such as a date column), raises `ValueError`.

The polars version counts all rows and returns a pandas DataFrame.

How to read it: [`plot_counts_over_time` in the reading guide](../guide/dates.md#plot_counts_over_time).

## `plot_target_rate_over_time`

```python
plot_target_rate_over_time(df, target, column, period="month")
```

Draws one 8×6-inch figure of two panels that share the time axis, titled `<target> rate by <period> of <column>`, shown and closed straight away: on top, the target rate of each period of the date column `column` as a line, with the baseline (the target rate of all rows with a known target, as in `target_rate_table`'s `(all rows)` row) as a dashed line across it; below, the rows of each period as bars. The periods and the date rules are those of `plot_counts_over_time`: `period` is `"day"`, `"week"` (weeks start on Monday), `"month"`, `"quarter"` or `"year"`, and a column of text raises `ValueError` saying to parse it first. The target rules are those of `target_rate_table`: a binary `target` (0/1 or True/False; 1/True is the positive class).

Rows with a missing date and rows with a missing target are left out, and each count is printed when there are any.

Returns, without displaying it, a table indexed by `period` (each period's first day), with every period from the first to the last: `n`, `n_positive` and `target_rate` (`n_positive / n`, 0 to 1). A period with no rows has `n` 0 and a missing `target_rate`, drawn as a gap in the line.

With no rows to plot it prints `No rows to plot.`, draws nothing and returns the empty table.

An unknown column or period, a column that is not a date column, or a target that is not binary raises `ValueError`.

The polars version uses all rows and returns a pandas DataFrame.

How to read it: [`plot_target_rate_over_time` in the reading guide](../guide/dates.md#plot_target_rate_over_time).

## `calendar_counts`

```python
calendar_counts(df, columns=None)
```

Shows (whole, in display form: rounded, with no index column added) and returns, for every date column (a date or datetime dtype, with or without times of day), or the named `columns` in the order given, its rows by the two calendar parts, day of the week and month of the year, and by year. The `part` column holds them in this order: `day of week` (`Monday` to `Sunday`), `month` (`January` to `December`) and `year` (every year from the first to the last, as text such as `"2024"`). Every level is listed, with an `n` of 0 where it has no rows.

One long table with a plain 0..n index: `column`, `part`, `level`, `n` and `pct` (percent of the column's rows that have a date, so each part of each column adds up to 100).

Rows with a missing date are left out, and their count is printed for each column that has any, worded as the date plots word it. A column with no dates at all has no rows in the table, and a printed line says so. With no date columns the table is empty.

A named column that is not in the frame, or is not a date column (a column of text is never parsed), raises `ValueError` naming it.

The polars version counts all rows and returns a pandas DataFrame.

How to read it: [`calendar_counts` in the reading guide](../guide/dates.md#calendar_counts).

## `days_between`

```python
days_between(df, first, second)
```

Shows (whole, in display form: rounded, with no index column added) and returns how far the date column `second` (such as an updated-on date) is from the date column `first` (such as an inserted-on date), in fixed buckets. Both are date columns (a date or datetime dtype; a column of text raises `ValueError` saying to parse it first), and they must differ.

Rows with a missing `first` are left out, and their count is printed when there are any.

One table with a plain 0..n index: `level`, `n` and `pct` (percent of the rows with a `first` date, so it adds up to 100). Every level is always listed, in this order, with an `n` of 0 where it has no rows:

| `level` | The rows whose `second` is |
| --- | --- |
| `second before first` | earlier than `first` |
| `same` | exactly equal to `first`, times of day included |
| `under 1 day`, `1 to 7 days`, `8 to 30 days`, `31 to 90 days`, `91 to 365 days`, `over 365 days` | later than `first`, by the whole days elapsed (the difference rounded down) |
| `(missing)` | missing |

With no row that has a `first` date, every `n` is 0 and every `pct` is missing.

Two columns with time zones, the same or different, are compared as instants: the time between them, whatever their zones.

An unknown column, a column that is not a date column, or the same column given as both raises `ValueError`.

The polars version uses all rows and returns a pandas DataFrame.

How to read it: [`days_between` in the reading guide](../guide/dates.md#days_between).
