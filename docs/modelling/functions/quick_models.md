# `quick_models`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `best_single_splits`

```python
best_single_splits(df, target, columns=None, min_rows_pct=5)
```

Shows (in display form, with no index column added) and returns, for each numeric feature, the one threshold that best separates the classes. The features are the integer and float columns other than the target, in column order, or only the named `columns`, each of which must be one of them; categorical (text, category and boolean) and date columns are left out, as `target_rate_table` already shows every level of a categorical feature.

For each feature, a scikit-learn decision tree of depth 1 (`DecisionTreeClassifier(max_depth=1)`, splitting by Gini impurity) is fitted on all the rows where the feature is present, none held out, with each side holding at least `min_rows_pct` percent of those rows (`min_samples_leaf=min_rows_pct / 100`). Its one cut is the threshold.

One row per feature, with a plain 0..n index: `feature`, `threshold` (midway between two neighbouring values), `n_below` and `target_rate_below` (the rows at or under the threshold, and the share of them in the positive class), `n_above` and `target_rate_above` (the same for the rows over it), `rate_gap` (the absolute difference of the two target rates) and `n_missing` (the rows, among those with a known target, where the feature is missing, left out of the cut).

A feature the tree cannot cut, because it holds a single value, too few rows to give each side its share, or values in the rows of one class only, has missing values in every column but `feature` and `n_missing`, and raises no error. Rows are ordered by `rate_gap`, largest first, ties in column order, features with no cut last.

The cut is the one with the lowest Gini impurity, not the one with the largest `rate_gap`: `rate_gap` is reported, not sought.

How to read it: [`best_single_splits` in the reading guide](../guide/quick_models.md#best_single_splits).
