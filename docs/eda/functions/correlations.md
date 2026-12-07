# `correlations`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `top_correlations`

```python
top_correlations(df, n=10)
```

Shows (in display form: rounded, with no index column added) and returns the `n` most strongly correlated pairs of numeric columns (`column_a`, `column_b`, `correlation`), strongest first by absolute value, each pair once.

Pearson, from the rows where both values are present; constant columns and undefined pairs are left out.

How to read it: [`top_correlations` in the reading guide](../guide/correlations.md#top_correlations).

## `plot_correlation_heatmap`

```python
plot_correlation_heatmap(df)
```

Draws the same correlations as a lower-triangle heatmap on a fixed -1 to 1 scale. Returns nothing.

How to read it: [`plot_correlation_heatmap` in the reading guide](../guide/correlations.md#plot_correlation_heatmap).
