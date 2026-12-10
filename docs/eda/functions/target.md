# `target`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `target_summary`

```python
target_summary(df, target)
```

Shows (whole, in display form, starting with a `class` column) and returns, for a binary `target` (0/1 or True/False; 1/True is the positive class), a table indexed by `class`: the classes found, `0` then `1` (False shows as 0, True as 1), then `(missing)` when the target is missing in some rows, each with `n` and `pct` (percent of all rows, missing target included). A target with a single class gives one class row.

Then prints one line with the baseline, the target rate of all rows with a known target, and the counts behind it: the rows of the positive class over the rows with a known target.

The target rules and errors are those of `target_rate_table`.

How to read it: [`target_summary` in the reading guide](../guide/target.md#target_summary).

## `plot_numeric_by_target`

```python
plot_numeric_by_target(df, target, columns=None)
```

Draws one 8×4-inch violin plot figure per numeric feature (or the named `columns`), in column order, split by the classes of `target`, whatever its dtype (a 0/1 integer target works), with one violin per class in sorted class order. Each figure is titled with its feature's name ("(all missing)" for a feature with no values), shown and closed straight away.

Shows (whole, in display form: rounded, with no index column added) and returns a table of each feature's `mean` and `median` per class. Rows with a missing target are left out. A feature named twice in `columns` is plotted and summarised once.

The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample, and each figure's title says "(sample of N of M rows)", but the table is always computed on all rows.

How to read it: [`plot_numeric_by_target` in the reading guide](../guide/target.md#plot_numeric_by_target).

## `target_rate_table`

```python
target_rate_table(df, target, columns=None, top_n=10, n_buckets=10)
```

Shows (whole, in display form, starting with `feature` and `level` columns) and returns, for a binary `target` (0/1 or True/False; 1/True is the positive class), one row per level of each categorical and numeric feature (or the named `columns`; never date columns), indexed by (`feature`, `level`) under an `(all rows)` baseline: `n`, `pct_rows` (percent of rows with a known target), `n_positive` and `target_rate` (`n_positive / n`, 0 to 1).

A categorical feature's levels are its `top_n` most frequent values, then `(other)`; a numeric feature's are its values if it has `n_buckets` or fewer, else `pd.qcut` equal-frequency buckets labelled like `(22.0, 28.0]`; then `(missing)`. Levels are text, and -0.0 reads as 0.0. Rows are matched to a level by value, not by text: in a pandas object column the number 1 and the text "1" are two levels, both shown as `1`, and 1, True and 1.0 are three levels, though Python takes them as equal. A value that is one of the [reserved labels](index.md) raises `ValueError`.

Rows with a missing target are left out; any other target raises `ValueError`.

How to read it: [`target_rate_table` in the reading guide](../guide/target.md#target_rate_table).

## `target_rate_by_segment`

```python
target_rate_by_segment(df, target, segment, columns=None, top_n=10, n_buckets=10, n_segments=5)
```

Shows (whole, in display form, starting with `feature` and `level` columns, then flattened headers such as `(all) | n` and `female | target_rate`) and returns the rows of `target_rate_table` (same target, features and levels; the `segment` feature is never a row), with two-level columns, segment then statistic: an `(all)` column group over all rows, then one column group per segment, each holding `n` and `target_rate`.

The segments are the levels of `segment` (categorical or numeric), formed by the same rules with `n_segments` in place of `top_n` and `n_buckets`. A level with no rows in a segment shows `n` 0 and a missing `target_rate`.

A `segment` that is the target, is not a column, is a date column or is named in `columns` raises `ValueError`. So, in pandas, do two segments written alike, such as the number 1 and the text "1" in an object column, since each column group is named by its segment's text.

How to read it: [`target_rate_by_segment` in the reading guide](../guide/target.md#target_rate_by_segment).

## `plot_target_rate_by_segment`

```python
plot_target_rate_by_segment(df, target, segment, columns=None, top_n=10, n_buckets=10, n_segments=5)
```

Draws what `target_rate_by_segment` returns (same arguments, features, levels, segments and errors) as one heatmap figure per feature, in column order: rows are the feature's levels, columns `(all)` then the segments.

Each cell is annotated with its `target_rate` and `n`; a cell with `n` 0 is blank. Colours diverge around the `(all rows)` baseline rate: blue from 0 up to it, red from it up to 1, each side reaching its full colour.

Each figure is 8 inches wide, taller with more levels, titled with the feature's name, shown and closed straight away. Returns nothing.

The polars version draws from all rows; it takes no `max_rows`.

How to read it: [`plot_target_rate_by_segment` in the reading guide](../guide/target.md#plot_target_rate_by_segment).

## `rank_features`

```python
rank_features(df, target, columns=None, top_n=10, n_buckets=10)
```

Shows (whole, in display form: rounded, with no index column added) and returns every feature of `target_rate_table` (same target, features, levels and errors; rows with a missing target left out) scored against the target, one row each: `feature`, `n_levels`, `cramers_v`, `auc` and `iv`, strongest `cramers_v` first, ties in column order.

`cramers_v` is the plain Cramér's V (no bias correction, 0 to 1) of the feature's levels, `(other)` and `(missing)` included, against the two classes; a feature with a single level, or a target with a single class, scores 0.

`auc`, for numeric features only, is the chance that a positive-class row has a higher value than an other-class row, ties counting half, from the rows where the feature is present: above 0.5 when higher values go with the positive class. It is missing for a categorical feature and when either class has no rows with a value.

`iv` is the feature's information value: the sum of the `iv_part` that `woe_table` shows at each of its levels. It is 0 or more, and 0 for a target with a single class.

Tells you which target rate tables to read first.

How to read it: [`rank_features` in the reading guide](../guide/target.md#rank_features).

## `woe_table`

```python
woe_table(df, target, columns=None, top_n=10, n_buckets=10)
```

Shows (whole, in display form, starting with `feature` and `level` columns) and returns, for the features and levels of `target_rate_table` (same target, features, levels and errors; `(other)` and `(missing)` included; rows with a missing target left out), one row per level, indexed by (`feature`, `level`), with no `(all rows)` row: `n`, `n_positive`, `pct_positive` (the level's percent of the positive class's rows), `pct_other` (its percent of the other class's rows), `woe` and `iv_part`.

`woe`, the weight of evidence, is the natural log of `pct_positive` over `pct_other`. `iv_part`, the level's part of the feature's information value, is (`pct_positive` - `pct_other`) / 100 times `woe`; `rank_features` sums them as `iv`.

A level where both classes have rows uses its own counts, so its row can be checked by hand. A level where one class has no rows has half a row added to both of its counts for `woe` and `iv_part` only, so both are finite; its counts and percents stay as counted. A level with no rows (an empty bucket), or a target with a single class, gives a missing `woe` and `iv_part`.

How to read it: [`woe_table` in the reading guide](../guide/target.md#woe_table).
