# `target`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `target_summary`

**What it is**

Counts the rows of each class of the target, and of `(missing)` when the target is missing in some rows, and prints the baseline: the target rate of all rows with a known target. It answers "how balanced is the target, and what rate is every other target rate read against?"

**What to look for**

- The baseline. In the demo data it is 0.232: 1,159 of 5,000 customers churned. Every target rate in the rest of the notebook is read against it, as the `(all rows)` row of `target_rate_table`.
- How uneven the classes are. The rarer the positive class, the lower the baseline, and a level's rate is then judged by how many times the baseline it is, not by how far from 0.5 it is: with a baseline of 0.05, a level at 0.15 is three times as likely to be positive, though most of its rows are still not.
- A `(missing)` row: those rows are left out of every target function, so check how many there are and whether they could differ from the rest.

**Traps**

- An uneven target makes every later target rate rest on few positive rows: a level of 100 rows at a baseline of 0.05 holds about 5 of them, so its rate swings by chance. Read each rate beside its `n`.
- A target with a single class has a baseline of 0 or 1, and every later target rate equals it: nothing can be learnt about the target from these data.
- The baseline is a share of these rows. If the rows were sampled, or filtered, it may not be the share in the population they come from.

**Read more**

- [Wikipedia: Base rate](https://en.wikipedia.org/wiki/Base_rate)
- [Wikipedia: Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy)

What it shows and returns: [`target_summary` in the function catalogue](../functions/target.md#target_summary).

## `plot_numeric_by_target`

**What it is**

Draws, for each numeric feature, one violin per class of the target: a smoothed outline of where the feature's values lie, wide where they are common. A table gives each feature's mean and median per class. It answers "do the classes differ on this feature?"

**What to look for**

- Violins at different heights or of different shapes: a feature that separates the classes. In the demo data churned customers have shorter `tenure_months`, a median of 8 months against 14.
- Violins that look alike, as `income`'s do: alone, the feature says little about the target, though it may matter within a segment (`target_rate_by_segment`).
- A mean far from its median: a long tail pulls the mean.
- A clear difference: `rank_features` gives its strength as `auc`, and `target_rate_table` shows where along the feature the target rate changes.

**Traps**

- A violin is smoothed, so it blurs a feature with few distinct values, such as the 0/1 `is_test`.
- A long tail squashes the rest: `income` reaches 392,700, so most of its values are squeezed into a small part of the plot.
- The polars version plots a sample of large data (above `max_rows`, as each title says) while its table uses all rows.

**Read more**

- [Wikipedia: Violin plot](https://en.wikipedia.org/wiki/Violin_plot)
- [seaborn: `violinplot`](https://seaborn.pydata.org/generated/seaborn.violinplot.html)

What it shows and returns: [`plot_numeric_by_target` in the function catalogue](../functions/target.md#plot_numeric_by_target).

## `target_rate_table`

**What it is**

Gives the target rate (the share of rows in the positive class) at each level of each feature: a categorical feature's most frequent values and `(other)`, a numeric feature's buckets of about equal rows. The first row, `(all rows)`, is the baseline over every row. It answers "which levels have more, or fewer, positive rows than usual?"

**What to look for**

- Each level's `target_rate` against the baseline, beside its `n`. In the demo data the baseline is 0.232; customers without `autopay` churn at 0.310 (1,955 rows).
- A steady rise or fall across a numeric feature's buckets: `tenure_months` falls from about 0.31 to 0.047 in `(42.0, 72.0]`.
- A `(missing)` level far from the baseline: being missing goes with the target, either as a signal in itself or as a sign of how the data was gathered.
- Which features to read first: ask `rank_features`.

**Traps**

- A target rate that rests on few rows swings by chance: `customer_id`'s levels hold 2 rows each, so their rates of 0, 0.5 and 1 mean nothing.
- `(other)` lumps levels together and can hide one that differs.
- A sentinel is a real value here: `income`'s `-999` sits in its lowest bucket.

**Read more**

- [Wikipedia: Base rate](https://en.wikipedia.org/wiki/Base_rate), the share a level's rate is read against.
- [pandas: `qcut`](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html), which makes the equal-frequency buckets.

What it shows and returns: [`target_rate_table` in the function catalogue](../functions/target.md#target_rate_table).

## `target_rate_by_segment`

**What it is**

The levels and target rates of `target_rate_table`, repeated within each segment: each level of one more feature, the `segment`. The `(all)` columns cover all rows, then each segment has its own `n` and `target_rate`. It answers "does a feature's link to the target change from one segment to another?"

**What to look for**

- The `(all rows)` row: each segment's own target rate. In the demo data the `basic` plan churns at 0.302, `standard` and `premium` at about 0.17.
- A level's rate in each segment, set against that segment's own rate. The same gap in every segment: the two features act separately. A gap that grows, shrinks or flips between segments: the two features work together [an interaction], and neither tells the whole story alone. In the demo data customers without `autopay` churn more in every plan.
- `plot_target_rate_by_segment` draws the same table as heatmaps.

**Traps**

- Each segment holds only some of the rows: a cell's `n` is far smaller than its level's, so read every rate beside its `n`. A cell with `n` 0 has no rate.
- Many cells means some differ by chance: one striking cell is a lead, not a finding.

**Read more**

- [Wikipedia: Interaction (statistics)](https://en.wikipedia.org/wiki/Interaction_%28statistics%29)
- [Wikipedia: Simpson's paradox](https://en.wikipedia.org/wiki/Simpson%27s_paradox): a pattern within segments that reverses over all rows.

What it shows and returns: [`target_rate_by_segment` in the function catalogue](../functions/target.md#target_rate_by_segment).

## `plot_target_rate_by_segment`

**What it is**

Draws the table of `target_rate_by_segment` as one heatmap per feature: a row per level, a column for `(all)` and each segment, each cell showing its `target_rate` and `n`. Colour places a cell's rate against the `(all rows)` baseline: blue below, red above, deeper the further away.

**What to look for**

- A row whose colour changes across the segments: the level's link to the target depends on the segment (the two features work together).
- A row of one colour throughout: the link holds in every segment, as the demo data's `(42.0, 72.0]` bucket of `tenure_months` is blue throughout.
- A column red, or blue, nearly all the way down: the segment itself differs from the baseline, as `basic` does.

**Traps**

- Colours compare each cell with the baseline over all rows, not with its segment's own rate, so a high-rate segment looks red throughout.
- The two sides differ in scale: blue spans 0 to the baseline, red the baseline to 1. With the demo's baseline of 0.232, a fall of 0.1 looks deeper than a rise of 0.1.
- A deep colour can rest on a few rows: read the cell's `n`.

**Read more**

- [Wikipedia: Heat map](https://en.wikipedia.org/wiki/Heat_map)
- [seaborn: `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
- [matplotlib: `TwoSlopeNorm`](https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.TwoSlopeNorm.html), a colour scale centred on a chosen value.

What it shows and returns: [`plot_target_rate_by_segment` in the function catalogue](../functions/target.md#plot_target_rate_by_segment).

## `rank_features`

**What it is**

Scores every feature against the target, strongest first, to say which target rate tables to read first. `cramers_v` (Cramér's V) measures how much the target rate changes from level to level, from 0 when every level has the same rate to 1 when each level holds one class only; `auc`, for numeric features, is the chance that a random positive-class row has a higher value than a random other-class row; `iv`, the information value, adds up how far apart the feature's levels hold the two classes (see `woe_table`).

**What to look for**

- The top few features: in the demo data `tenure_months` leads (0.197), then `plan` and `autopay`.
- `auc` above 0.5: higher values go with the positive class; below 0.5, lower values do. The further from 0.5, the stronger: `tenure_months` scores 0.375, as churned customers have shorter tenure.
- A clear `cramers_v` with `auc` near 0.5: the target rate rises and falls along the feature, as in a U shape.
- `iv` as a second opinion on the order, read by the rule of thumb in `woe_table`'s entry: in the demo data `tenure_months` scores 0.293 (medium), `plan` 0.131 and `autopay` 0.121.

**Traps**

- Cramér's V tends to rise with the number of levels, and with levels of few rows: read it beside `n_levels`. In the demo data `customer_id` and `full_name` score above `income`.
- A score close to perfect suggests the feature holds the answer, such as a value recorded after the target is known. In the demo data `exit_survey_score`, asked only of customers who churned, scores a `cramers_v` of 1 and an `iv` of 15.3.
- `iv` also rises with levels of few rows, for the same reason as Cramér's V.

**Read more**

- [Wikipedia: Cramér's V](https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V)
- [Wikipedia: Receiver operating characteristic](https://en.wikipedia.org/wiki/Receiver_operating_characteristic), whose area under the curve is `auc`.
- [Wikipedia: Leakage (machine learning)](https://en.wikipedia.org/wiki/Leakage_%28machine_learning%29)
- [scikit-learn: `roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

What it shows and returns: [`rank_features` in the function catalogue](../functions/target.md#rank_features).

## `woe_table`

**What it is**

Gives two scores on the levels of `target_rate_table`. A level's weight of evidence (`woe`) compares its share of the positive class's rows (`pct_positive`) with its share of the other class's rows (`pct_other`), as the natural log of the first over the second: 0 when the shares are equal (the level's target rate is the baseline), above 0 when the level leans towards the positive class, below 0 when it leans away. A `woe` of 0.69 means the level holds twice as large a share of the positive class as of the other; -0.69, half. The feature's information value (`iv` in `rank_features`) adds up, level by level, the gap between the two shares times its `woe` (`iv_part`): it is 0 when every level holds both classes in the same proportion and grows as the levels pull the classes apart. It answers "how far does each level, and the feature as a whole, separate the two classes?"

**What to look for**

- Check one row by hand to learn the calculation: `woe` is ln(`pct_positive` / `pct_other`), and `iv_part` is (`pct_positive` - `pct_other`) / 100 times `woe`. In the demo data customers without `autopay` hold 52.3% of the churned rows and 35.1% of the others: `woe` is ln(52.3 / 35.1) = 0.398, above 0 as they churn more, and `iv_part` is 0.172 × 0.398 = 0.068.
- `woe` steady in sign and growing across a numeric feature's buckets: the target rate moves one way along it. `tenure_months` runs from about 0.4 in its short buckets down to -1.811 in `(42.0, 72.0]`.
- The levels with the largest `iv_part`: they make up most of the feature's information value.
- The feature's `iv`, read by a rule of thumb from credit scoring, with no theory behind it: under 0.02 the feature says next to nothing about the target, 0.02 to 0.1 a little, 0.1 to 0.3 a medium amount, 0.3 to 0.5 a lot, and over 0.5 it is too good to be true, so check it for leakage.

**Traps**

- A level where one class has no rows would have an infinite `woe`, so half a row is added to both of its counts. Its `woe` then depends on that half row and on the level's size, not only on the data: read it as "very large". In the demo data every level of `exit_survey_score` holds one class only, so its scores 1 to 5 get a `woe` from 5.8 to 7.9, its `(missing)` level -7.7, and the feature an `iv` of 15.3.
- A level of few rows swings by chance, as in `target_rate_table`: read `woe` beside `n`.
- `(other)` lumps levels together, and the buckets of a numeric feature are one choice among many: other buckets give other scores.
- Credit scoring often writes weight of evidence the other way up, the good (other-class) share over the bad (positive-class) share. That flips the sign of every `woe` and leaves the information value the same.

**Read more**

- [Wikipedia: Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence): the information value is its symmetric form (Jeffreys' divergence) between the two classes' shares across the levels.
- [Wikipedia: Additive smoothing](https://en.wikipedia.org/wiki/Additive_smoothing), of which the added half row is an instance.
- [Wikipedia: Leakage (machine learning)](https://en.wikipedia.org/wiki/Leakage_%28machine_learning%29)

What it shows and returns: [`woe_table` in the function catalogue](../functions/target.md#woe_table).
