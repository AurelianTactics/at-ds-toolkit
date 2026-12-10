# `correlations`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `top_correlations`

```python
top_correlations(df, n=10, method="pearson")
```

Shows (whole, in display form: rounded, with no index column added) and returns the `n` most strongly correlated pairs of numeric columns (`column_a`, `column_b`, `correlation`), strongest first by absolute value, each pair once.

`method` is `"pearson"` or `"spearman"`, the Pearson correlation of the ranks, ties sharing their average rank; any other raises `ValueError`. Either is computed for each pair from the rows where both values are present, and Spearman ranks within those rows, as pandas does. Constant columns and undefined pairs are left out.

How to read it: [`top_correlations` in the reading guide](../guide/correlations.md#top_correlations).

## `plot_correlation_heatmap`

```python
plot_correlation_heatmap(df, method="pearson", cluster=True)
```

Draws the correlations that `top_correlations` gives for the same `method` as an annotated lower-triangle heatmap on a fixed -1 to 1 scale, titled `Pearson correlation` or `Spearman correlation`. Any other `method` raises `ValueError`.

With `cluster=True` the columns are ordered by scipy's hierarchical clustering with average linkage on 1 minus the absolute correlation (an undefined pair counts as no correlation), so columns that go together sit side by side. With `cluster=False` they are in dataset order. The values drawn are the same either way. Shows the figure, then closes it. Returns nothing.

How to read it: [`plot_correlation_heatmap` in the reading guide](../guide/correlations.md#plot_correlation_heatmap).

## `top_associations`

```python
top_associations(df, n=10, top_n=10, n_buckets=10)
```

Shows (whole, in display form, with no index column added) and returns the `n` most strongly associated pairs of categorical and numeric columns, strongest first (ties in dataset order), each pair once, with a plain 0..n index. Its columns:

- `column_a`, `column_b`, `cramers_v`: the pair and its association.
- `n_levels_a`, `n_levels_b`: the number of levels of each column, as the pair's cross table forms them.
- `level_a`, `level_b`: the pair's strongest pair of levels, as text.
- `pct_b_in_a`: the percent (0 to 100) of the rows at `level_a` that are at `level_b`.
- `pct_b_all`: the percent of all rows at `level_b`.

So a row reads: when `plan` is `premium`, 92% of rows have `support` = `priority`, against 20% of all rows.

The association of a pair is the plain Cramér's V (no bias correction, the one `rank_features` uses) of the cross table of the two columns' levels, formed by the rules of `cross_table` with the same `top_n` and `n_buckets`, `(other)` and `(missing)` included: `cross_table(df, column_a, column_b, percent=None)` shows the counts behind it, and with `percent="row"` its cell at `level_a`, `level_b` is `pct_b_in_a`. Every categorical and numeric column takes part; date columns are left out. A column with a single level scores 0 with every other column. The polars version counts on all rows.

The strongest pair of levels is the cell of the cross table that adds most to the chi-square, (observed - expected)² / expected, among the cells with more rows than expected; ties go to the first cell in level order, `column_a`'s levels first, then `column_b`'s. It can be a `(missing)` or `(other)` level, or a bucket. A pair that scores 0 for want of levels (fewer than two levels with rows on either side) has `level_a`, `level_b` and the two percents missing.

How to read it: [`top_associations` in the reading guide](../guide/correlations.md#top_associations).

## `plot_association_heatmap`

```python
plot_association_heatmap(df, top_n=10, n_buckets=10, cluster=True)
```

Draws the associations that `top_associations` gives for the same `top_n` and `n_buckets` as an annotated lower-triangle heatmap on a fixed 0 to 1 scale, titled `Association (Cramér's V)`. Shows the figure, then closes it.

With `cluster=True` the columns are ordered as in `plot_correlation_heatmap`: scipy's hierarchical clustering with average linkage on 1 minus the association, so columns that go together sit side by side. With `cluster=False` they are in dataset order. The values drawn are the same either way. With fewer than two categorical or numeric columns it prints a line and draws nothing. Returns nothing.

How to read it: [`plot_association_heatmap` in the reading guide](../guide/correlations.md#plot_association_heatmap).
