# `dates`

Part of the [function catalogue](index.md), which states the rules these entries share.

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

An unknown column, a column that is not a date column, or the same column given as both raises `ValueError`.

The polars version uses all rows and returns a pandas DataFrame.

How to read it: [`days_between` in the reading guide](../guide/dates.md#days_between).
