# `correlations`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `top_correlations`

**What it is**

Ranks the pairs of numeric columns by Pearson correlation: a number from -1 to 1 that says how close a pair's values lie to a straight line. Near 1 they rise together, near -1 one falls as the other rises, near 0 there is no straight-line link. It answers "which numeric columns move together?"

**What to look for**

- A pair near 1 or -1: two columns that say nearly the same thing.
- The target, if it is numeric, as a 0/1 target is. In the demo data `tenure_months` and `churned` are the strongest pair, at about -0.19: long-standing customers may churn less. Follow up with `plot_numeric_by_target` and `rank_features`.
- A pair stronger than expected: is one column made from the other, or from the target?

**Traps**

- Pearson sees straight lines only: a strong curved link, such as a U shape, can score near 0.
- A few extreme values can swing it, and a sentinel such as `income`'s `-999` counts as a real value.
- A nearly constant column, such as `is_test` (10 ones in 5,000 rows), gives a correlation resting on a handful of rows.
- Correlation is not cause.

**Read more**

- [Wikipedia: Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
- [Wikipedia: Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet): one correlation, four very different shapes.
- [pandas: `DataFrame.corr`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html)
- [polars: `polars.corr`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.corr.html)

What it shows and returns: [`top_correlations` in the function catalogue](../functions/correlations.md#top_correlations).

## `plot_correlation_heatmap`

**What it is**

Draws the correlations that `top_correlations` ranks as a heatmap: one cell per pair of numeric columns, coloured by the pair's correlation, each pair once in the lower triangle. The colours run on a fixed scale from -1 to 1, so a colour means the same strength in every dataset. It answers "where are the strong pairs, and do some columns move as a block?"

**What to look for**

- Strongly coloured cells: strong pairs, positive or negative. `top_correlations` gives their exact values.
- A block of strong cells across several columns: columns that measure one thing, where one or two may be enough.
- The target's cells, if it is numeric (`churned` in the demo data): the numeric features that move with it.
- A numeric column absent from the grid, such as the constant `data_version`: it has no correlation to draw.

**Traps**

- Those of `top_correlations`: straight lines only, extreme values and sentinels, nearly constant columns.
- A faint cell is not proof of no link: a curved one can score near 0.
- Nearby shades are hard to tell apart; read exact values from `top_correlations`.

**Read more**

- [Wikipedia: Heat map](https://en.wikipedia.org/wiki/Heat_map)
- [Wikipedia: Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
- [seaborn: `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)

What it shows and returns: [`plot_correlation_heatmap` in the function catalogue](../functions/correlations.md#plot_correlation_heatmap).
