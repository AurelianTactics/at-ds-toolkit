# `summaries`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `numeric_summary`

```python
numeric_summary(df, percentiles=None)
```

Shows (whole, in display form, starting with a `column` column, with `count` as a whole number) and returns one row per numeric column (integer or float), indexed by column name: the `describe` statistics with the chosen percentiles (fractions, default `[0.25, 0.5, 0.75]`), plus `n_zeros` and `n_unique`, then `skew` (the sample skewness as pandas computes it; 0 for a constant column, missing with fewer than three values) and `n_outliers` (the outliers: values more than 1.5 times the interquartile range below the first quartile or above the third, with quartiles by linear interpolation, as a box plot marks them).

How to read it: [`numeric_summary` in the reading guide](../guide/summaries.md#numeric_summary).

## `categorical_summary`

```python
categorical_summary(df, rare_pct=1)
```

Shows (whole, in display form, starting with a `column` column) and returns one row per categorical column (string, category, boolean), indexed by column name: `n_unique` distinct non-missing values, the most frequent value `top` (ties go to the value that sorts first as text, whatever the declared order of the categories) and `top_pct`, its percent of all rows, then `n_rare`, the number of rare levels: distinct non-missing values each held by less than `rare_pct` percent of all rows.

How to read it: [`categorical_summary` in the reading guide](../guide/summaries.md#categorical_summary).

## `level_counts`

```python
level_counts(df, columns=None, top_n=10)
```

Shows (whole, in display form: rounded, with no index column added) and returns, for every column of every dtype (or the named `columns`), the counts of its levels: its `top_n` most frequent non-missing values (ties go to the value that sorts first as text), then `(other)` for the rest, then `(missing)`, which is never cut off.

One long table with a plain 0..n index: `column`, `level` (text; -0.0 reads as 0.0), `n` and `pct` (percent of all rows, so each column's adds up to 100).

An unknown column raises `ValueError`, and so does a value that is one of the [reserved labels](index.md).

How to read it: [`level_counts` in the reading guide](../guide/summaries.md#level_counts).

## `cross_table`

```python
cross_table(df, row, column, percent="row", top_n=10, n_buckets=10)
```

Shows (whole, in display form: the row levels as a plain column named after `row`, rounded) and returns the cross table of two categorical or numeric columns, indexed by the row levels: `(rows)` (the row level's count), then one column per level of `column`, so a level named `n` gets its own column.

Levels follow the rules of `target_rate_table`: the `top_n` most frequent values, `(other)`, `(missing)`, and up to `n_buckets` equal-frequency buckets for a numeric column with more values.

Each cell is the percent (0 to 100) of its row (`percent="row"`), of its column level (`"column"`) or of all rows (`"all"`), or the count (`None`); a pair of levels with no rows is 0.

An unknown column, a date column, the same column twice or an unknown `percent` raises `ValueError`.

How to read it: [`cross_table` in the reading guide](../guide/summaries.md#cross_table).

## `similar_levels`

```python
similar_levels(df, columns=None, n=100)
```

Shows (whole, with no index column added) and returns the largest groups of levels of every categorical column (or the named `columns`) that are the same thing written differently: levels whose shared form (the text lowercased, each run of characters that are not letters or digits made one space, spaces at the ends removed) is shared with another level of the same column. A group is one column's levels that share a form. `Web Search`, `web-search` and `WEB_SEARCH ` share `web search`; `E-mail` and `email` do not.

One long table with a plain 0..n index: `column`, `shared_form`, `level` (text) and `n`. The groups come by their total rows, most first, across all columns (ties go to the earlier column, then to the shared form that sorts first as text); within a group the levels come by `n` (most first; ties go to the level that sorts first as text). Missing values are not a level.

No group is cut: whole groups are kept, in that order, while the table has at most `n` rows, and the largest group is always kept, even when it alone has more. When groups are left out, it first prints one line, such as `44 of 605 groups of similar levels are shown, the largest first.` The `similar levels` data check of [`findings`](findings.md#findings) still counts every group. `n` is named as in `top_correlations`; in the polars package `max_rows` means something else, the most rows to sample.

When nothing is found it prints `No column has similar levels.` and returns the empty table. Only reports: `df` is not changed.

A named column that is unknown or not categorical raises `ValueError`.

How to read it: [`similar_levels` in the reading guide](../guide/summaries.md#similar_levels).
