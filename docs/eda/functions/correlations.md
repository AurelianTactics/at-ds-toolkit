# `correlations`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `top_correlations`

```python
top_correlations(df, n=10, method="pearson")
```

Shows (in display form: rounded, with no index column added) and returns the `n` most strongly correlated pairs of numeric columns (`column_a`, `column_b`, `correlation`), strongest first by absolute value, each pair once.

`method` is `"pearson"` or `"spearman"`, the Pearson correlation of the ranks, ties sharing their average rank; any other raises `ValueError`. Either is computed for each pair from the rows where both values are present, and Spearman ranks within those rows, as pandas does. Constant columns and undefined pairs are left out.

How to read it: [`top_correlations` in the reading guide](../guide/correlations.md#top_correlations).

## `plot_correlation_heatmap`

```python
plot_correlation_heatmap(df, method="pearson", cluster=True)
```

Draws the correlations that `top_correlations` gives for the same `method` as an annotated lower-triangle heatmap on a fixed -1 to 1 scale, titled `Pearson correlation` or `Spearman correlation`. Any other `method` raises `ValueError`.

With `cluster=True` the columns are ordered by scipy's hierarchical clustering with average linkage on 1 minus the absolute correlation (an undefined pair counts as no correlation), so columns that go together sit side by side. With `cluster=False` they are in dataset order. The values drawn are the same either way. Returns nothing.

How to read it: [`plot_correlation_heatmap` in the reading guide](../guide/correlations.md#plot_correlation_heatmap).
