# `quick_models`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `best_single_splits`

**What it is**

For each numeric feature, the one threshold that best separates the classes, found by a decision tree with a single cut (a decision stump). The tree tries every threshold between two neighbouring values and keeps the one that leaves the two sides purest, by Gini impurity. The table reads the cut as two target rates: the rows at or under the threshold, and the rows over it. It answers "where does this feature turn, and how much does the target rate change there?", which the target rate tables, with their equal-frequency buckets, do not say.

**What to look for**

- The top few features by `rate_gap`: in the demo data `tenure_years` leads, cut at 2.25 years: 3,959 customers at or under it churn at 0.268, and 1,041 over it at 0.095. `tenure_months`, a near copy, cuts at 26.5 months with almost the same rates.
- A threshold at a round or telling value, such as a contract length, a price step or a sentinel: it may say how the feature was made.
- `n_below` and `n_above`: a cut with few rows on one side describes few customers, however large its gap.
- `n_missing`: the cut says nothing about those rows. In the demo data `income` leaves out 140 missing rows.
- A feature with no cut: a constant column (in the demo data `data_version`), a near-constant one whose rarer values hold fewer than `min_rows_pct` percent of the rows (`is_test`, 1 in 10 of 5,000 rows), or one present only in the rows of one class, as `exit_survey_score`, asked only of customers who churned, is. Its 3,841 missing rows are every customer who stayed: read `target_rate_table`, which shows `(missing)` as a level, and suspect leakage.
- Then read `target_rate_table` for the top features, to see the whole shape around the cut.

**Traps**

- A best single split is the sharpest cut, not the only one. Other thresholds can give nearly the same gap, and the target rate can rise and fall more than once along a feature (a U shape), which one cut cannot show. The cut is chosen by Gini impurity, not by `rate_gap`, so a cut with a larger gap and a smaller side can lose.
- The split is found on all the rows given, none held out, so it looks a little better than it would on new rows: the threshold is the one that fits these rows best, and with few rows a part of its gap is chance.
- Sentinels count as values: in the demo data the 195 incomes of `-999` are 195 of the 432 rows below the `income` cut at 17,950. Read `numeric_summary` and the findings first.
- `min_rows_pct` (5 by default) is a rule of thumb. Raising it pushes the cut towards the middle and away from a small group at either end; lowering it lets the cut cut off a sliver of extreme values, or a sentinel, with a large gap that describes few rows. Too high, and a feature has no cut at all.
- Two features that carry the same information, such as `tenure_months` and `tenure_years`, each get their own cut and both rank high: the table does not say they are one signal.

**Read more**

- [Wikipedia: Decision stump](https://en.wikipedia.org/wiki/Decision_stump)
- [Wikipedia: Decision tree learning](https://en.wikipedia.org/wiki/Decision_tree_learning), whose Gini impurity picks the cut.
- [scikit-learn: Decision trees](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn: `DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

What it shows and returns: [`best_single_splits` in the function catalogue](../functions/quick_models.md#best_single_splits).

## `top_feature_pairs`

**What it is**

A scan for interactions. Two features interact when together they say more about the target than either says alone: in the demo data, a discount keeps web customers and loses store customers, and a bundle does the opposite, so neither `channel` nor `offer` says much alone, and the two together say a lot. `rank_features` and the target rate tables look at one feature at a time and miss this; `target_rate_by_segment` shows it, but only for a pair the owner picks.

So the function fits one small decision tree (at most 3 splits deep) on each feature alone and on every pair of features, and scores each tree by its AUC: the chance that a customer of the positive class, picked at random, gets a higher score than one of the other class, where 0.5 is a coin toss and 1 is perfect. Each tree is fitted on 70% of the rows and scored on the other 30%, the held-out rows, which it has never seen, so a tree cannot score well by memorising rows. A pair's `auc_gain` is how much its tree beats the better of its two features' trees alone. It answers "which features work together, including ones that say little alone?", without reading hundreds of trees.

**What to look for**

- The top pair, and how far it leads. In the demo data `channel` and `offer` lead by far: their tree's `auc` is 0.757, alone 0.531 and 0.489, a gain of 0.226, where the next pairs gain about 0.05.
- A pair whose `auc_a` and `auc_b` are both near 0.5 and whose `auc` is well above: two features that say little alone and a lot together, as `channel` and `offer`. These are the pairs the scan is for.
- A pair with one strong feature and a small gain, such as `autopay` and `tenure_months` (gain 0.051): mostly two features that each say something, adding up.
- The same pair twice, such as `tenure_months` and `tenure_years` each paired with `autopay`: two features that carry the same information. Read them as one.
- Then draw the pair: `plot_target_rate_by_segment(df, target, feature_a, columns=[feature_b])` shows the target rate in each cell of the two features, and `target_rate_by_segment` gives the numbers.
- To see the best pairs outright, sort the returned table by `auc`.

**Traps**

- A pair's gain mixes working together with simply adding up. Two features that each say a little, and nothing more together, still gain: their tree uses both. Only a pair whose features are weak alone and strong together is plainly an interaction; read the cells with `plot_target_rate_by_segment` before believing one.
- A pair that only works together is missed when the cut to `max_features` applies. Above 50 features (by default) only those with the highest AUC alone are paired, and the features that say little alone, the very ones an interaction can hide in, are the first left out. The printed line says how many. Raise `max_features`, or name fewer `columns`, so that every pair is scanned; the scan's time grows with the square of the features.
- A small gain on few held-out rows may be chance. With 1,500 held-out rows, as in the demo data, a gain of 0.01 to 0.02 is within the noise; with a few hundred, much larger gains are. Try another `seed`: a real pair stays near the top.
- A tree on one feature can score below 0.5 on the held-out rows (`offer` scores 0.489 in the demo data): it found a pattern in the fitting rows that is not there in the others. That counts against nothing; it is a feature that says nothing alone.
- `max_depth` (3 by default) keeps each tree small enough to be a two-way picture. Deeper trees can find finer patterns but fit noise in one feature alone too. The 1% leaf rule stops a tree carving out a handful of rows; it is fixed.
- A categorical feature enters as its `n_levels` most frequent levels, `(other)` and `(missing)`. A pattern in rare levels is folded into `(other)`; raise `n_levels` to see it.
- The AUCs are those of small quick trees, a rough guide to how features work together, not an estimate of what a tuned model would reach.

**Read more**

- [Wikipedia: Interaction (statistics)](https://en.wikipedia.org/wiki/Interaction_(statistics))
- [Wikipedia: Receiver operating characteristic](https://en.wikipedia.org/wiki/Receiver_operating_characteristic), whose area under the curve is the AUC.
- [Wikipedia: Training, validation, and test data sets](https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets), on held-out rows.
- [scikit-learn: Decision trees](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn: `DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

What it shows and returns: [`top_feature_pairs` in the function catalogue](../functions/quick_models.md#top_feature_pairs).
