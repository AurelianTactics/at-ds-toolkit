# `correlations`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `top_correlations`

**What it is**

Ranks the pairs of numeric columns by correlation: a number from -1 to 1 that says how far two columns rise and fall together, near 1 when they rise together, near -1 when one falls as the other rises. It answers "which numeric columns move together?" It comes in two kinds:

- **Pearson** (the default) says how close a pair's values lie to a straight line.
- **Spearman** (`method="spearman"`) is Pearson worked out on the ranks of the values (smallest 1, next 2, and so on, tied values sharing their average rank) in place of the values themselves. It says how steadily one column rises, or falls, as the other rises, whatever the shape: a pair that always rises together scores 1 even along a curve.

**What to look for**

- A pair near 1 or -1: two columns that say nearly the same thing. The demo data's strongest pair is `tenure_months` with `tenure_years`, 1.0: one is the other in years, so one of them is enough.
- The target, if it is numeric (a 0/1 target is). In the demo data `tenure_months` with `churned` is about -0.19: long-standing customers may churn less. Follow up with `plot_numeric_by_target` and `rank_features`.
- A pair stronger than expected: is one column made from the other, or from the target?
- When to read Spearman in place of Pearson: when a column is skewed, such as an income or a count, when a few extreme values or a sentinel could swing Pearson (Spearman uses only the order of the values, so one huge value counts as just the largest), or when you expect a steady but curved link. Run both: a pair whose Spearman is clearly stronger than its Pearson rises or falls steadily along a curve; a pair whose Pearson is clearly stronger rests on a few extreme rows.

**Traps**

- Neither finds a link that rises and then falls, such as a U shape or an upside-down U: both can score near 0. Pearson sees straight lines only, and Spearman steady rises or falls only. Plot the pair, or read the target rate of each bucket with `target_rate_table`.
- A few extreme values can swing Pearson; a sentinel such as `income`'s `-999` counts as a real value. Spearman is swung less, but a sentinel is still the smallest value of its column.
- A nearly constant column, such as `is_test` (10 ones in 5,000 rows), gives a correlation resting on a few rows.
- Correlation is not cause.

**Read more**

- [Wikipedia: Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
- [Wikipedia: Spearman's rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient)
- [Wikipedia: Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet): one correlation, four very different shapes.
- [pandas: `DataFrame.corr`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html)
- [polars: `polars.corr`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.corr.html)

What it shows and returns: [`top_correlations` in the function catalogue](../functions/correlations.md#top_correlations).

## `plot_correlation_heatmap`

**What it is**

Draws the correlations that `top_correlations` ranks, Pearson or Spearman as its title says, as a heatmap: one cell per pair of numeric columns, coloured by the pair's correlation, each pair once in the lower triangle. The colours run on a fixed scale from -1 to 1, so a colour means the same strength in every dataset. The columns are ordered so that columns that go together sit side by side: a clustering puts the pairs with the strongest correlation, either sign, next to each other, then joins the groups that are closest. It answers "where are the strong pairs, and do some columns move as a block?"

**What to look for**

- Strongly coloured cells: strong pairs, positive or negative. `top_correlations` ranks them.
- A block of strong cells across several neighbouring columns: columns that measure one thing, where one or two may be enough. In the demo data `tenure_months` and `tenure_years` sit side by side with a cell of 1.00.
- The target's cells, if it is numeric (`churned` in the demo data): the numeric features that move with it.
- The Spearman heatmap beside the Pearson one: a cell much stronger in Spearman is a steady but curved link.

**Traps**

- Those of `top_correlations`: neither method finds a link that rises and then falls; extreme values and sentinels swing Pearson; nearly constant columns.
- A faint cell is not proof of no link: a U-shaped one can score near 0.
- The order comes from the data, so it changes when the data changes. To compare with an earlier plot, or to find a column by its place in the dataset, use `cluster=False`, which keeps dataset order and draws the same values.
- Neighbours are not always a block: the clustering has to put every column somewhere, so a column with no strong pair still sits beside something. Read the cell, not the position.

**Read more**

- [Wikipedia: Heat map](https://en.wikipedia.org/wiki/Heat_map)
- [Wikipedia: Hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)
- [Wikipedia: Spearman's rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient)
- [seaborn: `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
- [scipy: `linkage`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)

What it shows and returns: [`plot_correlation_heatmap` in the function catalogue](../functions/correlations.md#plot_correlation_heatmap).
