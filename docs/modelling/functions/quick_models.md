# `quick_models`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `best_single_splits`

```python
best_single_splits(df, target, columns=None, min_rows_pct=5)
```

Shows (whole, in display form, with no index column added) and returns, for each numeric feature, the one threshold that best separates the classes. The features are the integer and float columns other than the target, or only the named `columns`, each of which must be one of them, in the dataset's column order whatever the order `columns` names them in; categorical (text, category and boolean) and date columns are left out, as `target_rate_table` already shows every level of a categorical feature.

For each feature, a scikit-learn decision tree of depth 1 (`DecisionTreeClassifier(max_depth=1)`, splitting by Gini impurity) is fitted on all the rows where the feature is present, none held out, with each side holding at least `min_rows_pct` percent of those rows (`min_samples_leaf=min_rows_pct / 100`). Its one cut is the threshold. `min_rows_pct` must be above 0 and at most 50, as no cut gives both sides more than half the rows; any other value raises `ValueError` naming `min_rows_pct`.

One row per feature, with a plain 0..n index: `feature`, `threshold` (midway between two neighbouring values), `n_below` and `target_rate_below` (the rows at or under the threshold, and the share of them in the positive class), `n_above` and `target_rate_above` (the same for the rows over it), `rate_gap` (the absolute difference of the two target rates) and `n_missing` (the rows, among those with a known target, where the feature is missing, left out of the cut).

The three counts are whole numbers. `n_below` and `n_above` are pandas nullable integers (`Int64`), so that a feature with no cut can leave them missing: they show as whole numbers, such as `3959`, and as `<NA>` when missing.

A feature the tree cannot cut, because it holds a single value, too few rows to give each side its share, or values in the rows of one class only, has missing values in every column but `feature` and `n_missing`, and raises no error. Rows are ordered by `rate_gap`, largest first, ties in the dataset's column order, features with no cut last.

The cut is the one with the lowest Gini impurity, not the one with the largest `rate_gap`: `rate_gap` is reported, not sought.

How to read it: [`best_single_splits` in the reading guide](../guide/quick_models.md#best_single_splits).

## `quick_importance`

```python
quick_importance(df, target, columns=None, method="rf", n_levels=10, test_pct=30, n_repeats=5, seed=0)
```

Shows (whole, in display form, with no index column added) and returns how far one model's AUC on held-out rows drops when each feature's values are shuffled. The features are the categorical and numeric columns other than the target, or only the named `columns`, each of which must be one of them, in the dataset's column order whatever the order `columns` names them in. A numeric feature goes to the model as itself. A categorical feature is reduced to its `n_levels` most frequent levels, then `(other)`, by the level rules of `target_rate_table`, and goes to the model as a pandas category. Missing values stay missing, and LightGBM handles them. A feature named `(random noise)`, drawn from a normal distribution by a generator seeded with `seed`, is added last. A feature of the data already named `(random noise)` raises `ValueError` naming it; a column of that name left out of `columns` is no clash.

`test_pct` percent of the rows are held out at random with `seed`, each class keeping its share (scikit-learn's `train_test_split` with `stratify`, the same held-out rows as `top_feature_pairs` for the same data and `seed`), and one LightGBM model (`lightgbm.LGBMClassifier`) is fitted on the other rows. `test_pct` must be above 0 and below 100; any other value raises `ValueError` naming `test_pct`, before anything else is checked. Too few rows to put a row of both classes among both the fitting rows and the held-out rows, as AUC needs, raise `ValueError` naming the target: a class with a single row, a `test_pct` that holds out or leaves fewer than 2 rows, or a class so rare that rounding leaves all its rows on one side.

- `method="rf"` (the default): LightGBM's random forest mode, `boosting_type="rf"`, with these fixed settings: 200 trees (`n_estimators=200`), each fitted on a random 63.2% of the fitting rows, drawn afresh for every tree (`subsample=0.632`, `subsample_freq=1`), and a random 60% of the features (`colsample_bytree=0.6`). The trees' predictions are averaged. LightGBM refuses random forest mode unless each tree sees a sample of the rows (`subsample` below 1 with `subsample_freq` above 0) or of the features (`colsample_bytree` below 1); both are switched on here.
- `method="boosted"`: LightGBM's boosted trees, `boosting_type="gbdt"`, with its default settings (100 trees, learning rate 0.1).
- Any other `method` raises `ValueError` naming it.

The trees of both have LightGBM's default size: at most 31 leaves, each with at least 20 rows. Both run on one thread with LightGBM's deterministic mode (`n_jobs=1`, `deterministic=True`, `force_row_wise=True`), so the same data and `seed` give the same table, and print nothing of their own (`verbose=-1`). The model is thrown away after the call.

Prints one line with the model's AUC on the held-out rows and the rows it was fitted on and scored on. When that AUC is 0.95 or above, prints a second line saying this is rarely real and a feature may hold the target's answer.

Importance is scikit-learn's permutation importance (`sklearn.inspection.permutation_importance`) on the held-out rows, scored by AUC (`scoring="roc_auc"`): each feature's values are shuffled among the held-out rows `n_repeats` times, with `seed`. One row per feature, `(random noise)` among them, with a plain 0..n index: `feature`, `auc_drop` (the held-out AUC less the AUC with the feature shuffled, averaged over the shuffles; it can be below 0) and `auc_drop_std` (the standard deviation of that drop over the shuffles).

Rows are ordered by `auc_drop`, largest first, with `(random noise)` in its sorted place. Ties keep the dataset's column order (whatever the order named in `columns`), with `(random noise)` last among them: when one feature gives the answer away, every other `auc_drop` is exactly 0, and they keep that order.

How to read it: [`quick_importance` in the reading guide](../guide/quick_models.md#quick_importance).

## `top_feature_pairs`

```python
top_feature_pairs(df, target, columns=None, top_n=10, max_depth=3, max_features=50, n_levels=10, test_pct=30, seed=0)
```

Shows (whole, in display form, with no index column added) and returns the pairs of features whose small tree gains most in AUC over the better of their two features alone. The features are the categorical (text, category and boolean) and numeric columns other than the target, or only the named `columns`, each of which must be one of them, in the dataset's column order whatever the order `columns` names them in; date columns are never features.

`test_pct` percent of the rows are held out, chosen at random with `seed`, each class keeping its share (`train_test_split(..., stratify=...)`); the rest are the fitting rows. As for `quick_importance`, a `test_pct` that is not above 0 and below 100 raises `ValueError` naming `test_pct`, and too few rows to put a row of both classes among both raise `ValueError` naming the target. One scikit-learn decision tree (`DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=0.01, random_state=seed)`, splitting by Gini impurity) is fitted for every pair of features and one for each feature alone, all on the same fitting rows, with no leaf smaller than 1% of them. Each tree is scored by its AUC on the held-out rows, each row scored by the share of the positive class in the leaf it falls in. A tree that finds no split scores 0.5.

A numeric feature enters a tree as itself, with missing values handled by the tree (at each split they go to the side that fits best). A categorical feature enters as one yes/no column per level: its `n_levels` most frequent levels, `(other)` and `(missing)`, by the level rules of `target_rate_table`, so a split reads as "is this level, or is not".

With `max_features` features or fewer, every pair is fitted. With more, only the `max_features` features with the highest AUC alone (ties to the one that comes first) are paired, and a printed line says how many were left out. A printed line gives the number of trees fitted and the rows fitted and scored.

One row per pair, with a plain 0..n index: `feature_a` and `feature_b` (the two features, in the dataset's column order), `auc` (the AUC of the pair's tree), `auc_a` and `auc_b` (the AUC of the tree on each feature alone) and `auc_gain` (`auc` minus the larger of `auc_a` and `auc_b`, exactly). Rows are ordered by `auc_gain`, largest first, ties in the dataset's column order, and only the first `top_n` are kept. To see the best pairs outright, sort the returned table by `auc`. Fewer than two features give an empty table with these columns, and no tree is fitted.

The same data and `seed` give the same table. No tree is returned or kept.

How to read it: [`top_feature_pairs` in the reading guide](../guide/quick_models.md#top_feature_pairs).
