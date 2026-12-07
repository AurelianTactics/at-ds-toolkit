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
