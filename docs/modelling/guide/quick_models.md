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
