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

## `top_feature_pairs`

```python
top_feature_pairs(df, target, columns=None, top_n=10, max_depth=3, max_features=50, n_levels=10, test_pct=30, seed=0)
```

Shows (in display form, with no index column added) and returns the pairs of features whose small tree gains most in AUC over the better of their two features alone. The features are the categorical (text, category and boolean) and numeric columns other than the target, in column order, or only the named `columns`, each of which must be one of them; date columns are never features.

`test_pct` percent of the rows are held out, chosen at random with `seed`, each class keeping its share (`train_test_split(..., stratify=...)`); the rest are the fitting rows. One scikit-learn decision tree (`DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=0.01, random_state=seed)`, splitting by Gini impurity) is fitted for every pair of features and one for each feature alone, all on the same fitting rows, with no leaf smaller than 1% of them. Each tree is scored by its AUC on the held-out rows, each row scored by the share of the positive class in the leaf it falls in. A tree that finds no split scores 0.5.

A numeric feature enters a tree as itself, with missing values handled by the tree (at each split they go to the side that fits best). A categorical feature enters as one yes/no column per level: its `n_levels` most frequent levels, `(other)` and `(missing)`, by the level rules of `target_rate_table`, so a split reads as "is this level, or is not".

With `max_features` features or fewer, every pair is fitted. With more, only the `max_features` features with the highest AUC alone (ties to the one that comes first) are paired, and a printed line says how many were left out. A printed line gives the number of trees fitted and the rows fitted and scored.

One row per pair, with a plain 0..n index: `feature_a` and `feature_b` (the two features, in column order), `auc` (the AUC of the pair's tree), `auc_a` and `auc_b` (the AUC of the tree on each feature alone) and `auc_gain` (`auc` minus the larger of `auc_a` and `auc_b`, exactly). Rows are ordered by `auc_gain`, largest first, ties in column order, and only the first `top_n` are kept. To see the best pairs outright, sort the returned table by `auc`. Fewer than two features give an empty table with these columns, and no tree is fitted.

The same data and `seed` give the same table. No tree is returned or kept.

How to read it: [`top_feature_pairs` in the reading guide](../guide/quick_models.md#top_feature_pairs).
