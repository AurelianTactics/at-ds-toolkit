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
- When to read Spearman in place of Pearson: when a column is skewed, such as an income or a count, when a few outliers or a sentinel could swing Pearson (Spearman uses only the order of the values, so one huge value counts as just the largest), or when you expect a pair to go together steadily but along a curve. Run both: a pair whose Spearman is clearly stronger than its Pearson rises or falls steadily along a curve; a pair whose Pearson is clearly stronger rests on a few outliers.

**Traps**

- Neither finds a pair where one column rises and then falls as the other rises, such as a U shape or an upside-down U: both can score near 0. Pearson sees straight lines only, and Spearman steady rises or falls only. Plot the pair, or read the target rate of each bucket with `target_rate_table`.
- A few outliers can swing Pearson; a sentinel such as `income`'s `-999` counts as a real value. Spearman is swung less, but a sentinel is still the smallest value of its column.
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
- The Spearman heatmap beside the Pearson one: a cell much stronger in Spearman is a pair that goes together steadily but along a curve.

**Traps**

- Those of `top_correlations`: neither method finds a U shape; outliers and sentinels swing Pearson; nearly constant columns.
- A faint cell is not proof that a pair does not go together: a U shape can score near 0.
- The order comes from the data, so it changes when the data changes. To compare with an earlier plot, or to find a column by its place in the dataset, use `cluster=False`, which keeps dataset order and draws the same values.
- Neighbours are not always a block: the clustering has to put every column somewhere, so a column with no strong pair still sits beside something. Read the cell, not the position.

**Read more**

- [Wikipedia: Heat map](https://en.wikipedia.org/wiki/Heat_map)
- [Wikipedia: Hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)
- [Wikipedia: Spearman's rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient)
- [seaborn: `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
- [scipy: `linkage`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)

What it shows and returns: [`plot_correlation_heatmap` in the function catalogue](../functions/correlations.md#plot_correlation_heatmap).

## `top_associations`

**What it is**

Ranks the pairs of columns by association: a number from 0 to 1 that says how strongly two columns go together, whatever their kind. Each column is first turned into levels, as `cross_table` does: a categorical column's most frequent values plus `(other)`, a numeric column's values or its equal-frequency buckets, and `(missing)`. The two columns' levels are then counted against each other in a cross table, and the score is Cramér's V of that table, the same score `rank_features` gives a feature against the target. In plain words, it compares each cell's count with the count it would hold if the two columns had nothing to do with each other (its row's share times its column's share of all rows): 0 when every cell holds what it would by chance, so knowing one column's level tells you nothing about the other's; 1 when each level of one column goes with a single level of the other. It answers "which columns go together?", including categorical columns and pairs that go together along a curve, which correlation leaves out.

Each pair also says what is behind its score. `n_levels_a` and `n_levels_b` count each column's levels in the cross table. `level_a` and `level_b` are the pair's strongest pair of levels: of the cells that hold more rows than chance would give, the one that adds most to the chi-square, the sum Cramér's V is made from (a tie goes to the first cell, in the order of `column_a`'s levels, then `column_b`'s). `pct_b_in_a` is the percent of the rows at `level_a` that are at `level_b`, and `pct_b_all` the percent of all rows at `level_b`. So a row reads: when `plan` is `premium`, 92% of rows have `support` = `priority`, against 20% of all rows. The two percents are those of `cross_table(df, column_a, column_b)`: its cell at `level_a`, `level_b`, and `level_b`'s share of all rows.

**What to look for**

- A pair near 1: two columns that say nearly the same thing, or one made from the other. In the demo data `exit_survey_score` goes with `churned` at 1, because the survey was only asked of customers who churned: a feature that holds the target. `tenure_months` with `tenure_years` scores about 0.95.
- Columns missing in the same rows: `(missing)` is a level, so they score high together. In the demo data `device_os` with `app_version` scores about 0.71.
- A pair stronger than its correlation, for two numeric columns: a pair that goes together but not along a straight line, such as a U shape, which correlation scores near 0.
- `pct_b_in_a` far from `pct_b_all`: the strongest pair of levels, in words. In the demo data, when `churned` is 1, 36% of customers have an `exit_survey_score` of 1.0, against 8% of all customers; when `device_os` is `(missing)`, so is `app_version`, for 100% of those customers, against 20% of all.
- `level_a` or `level_b` a `(missing)` or `(other)` level: the score comes from the missing rows, or from the rare values, and not from a value of the column.
- To see the rest of a pair, read `cross_table(df, column_a, column_b)`: the other levels whose counts are far from what chance would give.

**Traps**

- It has no sign: 1 can mean the two columns rise together, fall against each other, or go together in no order at all. Read the correlation, or the cross table, for the direction.
- For a numeric column, the score depends on how it is put into buckets. Two copies of one number can score below 1 when their buckets do not line up (`tenure_months` and `tenure_years`); a different `n_buckets` gives a different score.
- It tends to rise with the number of levels, and with levels of few rows: a column with many levels, such as a key, can score well above 0 with anything by chance. In the demo data `customer_id` scores 0.26 with `contact`, a column of emails, and 0.16 with `full_name`. The new columns show it: 12 and 11 levels, and a `level_b` that holds 0.04% of all rows. Compare pairs with similar numbers of levels, and keep `top_n` and `n_buckets` small for columns with many levels.
- The strongest pair of levels is one cell. A pair with many levels can have several cells far from chance; the cross table shows them all.
- A column with a single level, or with every value missing, scores 0 with every other column, and its pairs have no strongest pair of levels.
- Association is not cause.

**Read more**

- [Wikipedia: Cramér's V](https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V)
- [Wikipedia: Contingency table](https://en.wikipedia.org/wiki/Contingency_table)
- [Wikipedia: Pearson's chi-squared test](https://en.wikipedia.org/wiki/Pearson%27s_chi-squared_test)

What it shows and returns: [`top_associations` in the function catalogue](../functions/correlations.md#top_associations).

## `plot_association_heatmap`

**What it is**

Draws the associations that `top_associations` ranks as a heatmap: one cell per pair of categorical and numeric columns, coloured by the pair's Cramér's V, each pair once in the lower triangle. The colours run on a fixed scale from 0 to 1, so a colour means the same strength in every dataset. The columns are ordered as in `plot_correlation_heatmap`, so that columns that go together sit side by side. It answers "where are the strong pairs among all the columns, and do some go together as a block?"

**What to look for**

- Strongly coloured cells: strong pairs, which `top_associations` ranks.
- A block of strong cells across neighbouring columns: columns that say one thing, or that are missing in the same rows, as `device_os` and `app_version` in the demo data.
- The target's row and column: the features that go with it, which `rank_features` scores against it one by one.
- A cell much stronger than the same pair's cell in the correlation heatmap: a pair that goes together but not along a straight line.

**Traps**

- Those of `top_associations`: no sign, scores that depend on the buckets, and scores that rise with the number of levels, so columns with many levels light up across their row.
- The order comes from the data, so it changes when the data changes. Use `cluster=False` to keep dataset order; the values drawn are the same.
- Neighbours are not always a block: the clustering has to put every column somewhere. Read the cell, not the position.

**Read more**

- [Wikipedia: Cramér's V](https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V)
- [Wikipedia: Hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)
- [seaborn: `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)

What it shows and returns: [`plot_association_heatmap` in the function catalogue](../functions/correlations.md#plot_association_heatmap).
