# Settings

Each stage runs from its own yaml settings file. `read_settings(path)` reads a file into a plain dict with PyYAML's safe loader, and one plain function checks it against the known settings of its stage. A setting the check does not know stops the stage with one line that names it, so a typo is never silently ignored, and so does a missing setting that must be given. A test fails if the check accepts a setting that has no entry on this page.

PyYAML reads yaml 1.1: `yes`, `no`, `on` and `off` are booleans, a date such as `2023-01-01` is a date, and a number in exponent form needs a dot to be a number (`1.0e-3`, not `1e-3`, which is text).

## Experiment settings

`check_experiment_settings(settings)` checks an experiment's resolved settings; [the experiment stage](experiment.md) runs it first. Every setting below must be given, but for `split.by`, `treatment_settings` with the settings under it, `early_stopping_rounds` and `monotonic`. A setting of the wrong type, such as a seed written `"7"`, raises a TypeError; any other fault a ValueError. The demo project's settings file, `projects/customer_churn/experiments/base.yaml`, gives them all.

```yaml
table: CUSTOMER_CHURN
target: churned
key: customer_id
features: [plan, autopay, tenure_months, income]

seed: 7
split:
  method: random
  seed: 11
  test_rate: 0.2          # share of all rows
  validation_rate: 0.25   # share of the rows that are not test rows

algorithm: lightgbm
treatment: [categories]
hyperparameters: {n_estimators: 200, learning_rate: 0.05, n_jobs: 1, deterministic: true, force_row_wise: true, verbose: -1}
main_metric: auc
```

### `table`

The name of the table the experiment runs on. It is kept in the record; the experiment stage is handed the table as a DataFrame.

### `target`

The column that holds the binary target: 0/1 integers or True/False, the positive class being 1 or True.

### `key`

The column that identifies a row. Without `split.by`, it is the column the split hashes.

### `features`

The columns the model is fitted on, as a list of one or more column names. Each must be a column of the table.

### `seed`

The experiment's seed, a whole number, handed to the algorithm (LightGBM's `random_state`). It is apart from `split.seed`, so changing it changes the fit and keeps the row sets.

### `split`

The section that says how the rows are assigned to the training, validation and test rows (see [Row sets](experiment.md#row-sets)). A mapping of the settings below.

### `split.method`

How the rows are split. So far only `random`: each row by a hash of one column's value.

### `split.seed`

The split's seed, a whole number, hashed with each value. Changing it changes every row set.

### `split.by`

The column whose value is hashed, such as a customer, so that all the rows of one customer land in the same row set. Optional: without it, the `key` is hashed. A missing value in it stops the experiment.

### `split.test_rate`

The share of all rows that are test rows: a number above 0 and below 1. The share is near it, not exactly it.

### `split.validation_rate`

The share of the rows that are not test rows that are validation rows: a number above 0 and below 1. With `test_rate: 0.2` and `validation_rate: 0.25`, about 20% of the rows are test rows, 20% validation rows and 60% training rows.

### `algorithm`

The algorithm fitted: `lightgbm`, `woe` (the WoE model) or `iv` (the IV model) (see [Algorithms](experiment.md#algorithms)). The WoE model and the IV model need the `woe` treatment step as the last of the `treatment` steps; without it the experiment stops with one line. Both treat the features as independent, so when features are correlated their chances of the positive class are too extreme.

### `treatment`

The treatment steps, by name, in the order they are learned and applied: a list, which may be empty. So far `categories` and `woe` (see [Treatment steps](experiment.md#treatment-steps)).

### `treatment_settings`

Optional: a mapping of a treatment step's name to that step's own settings, below. Only `woe` has settings so far. A step's settings are used only when `treatment` lists the step, and are left alone when it does not.

```yaml
treatment: [woe]
treatment_settings:
  woe:
    n_buckets: 5
    top_n: 8
    edges: {tenure_months: [0, 6, 12, 24, 72]}
```

### `treatment_settings.woe.n_buckets`

Optional, 10 when not given: the most equal-frequency buckets the `woe` step makes of a numeric feature, a whole number of 1 or more. A numeric feature with this many distinct values or fewer has each value as a level. It is the `n_buckets` of `woe_table`.

### `treatment_settings.woe.top_n`

Optional, 10 when not given: the number of top levels the `woe` step keeps of a categorical feature, the rest being `(other)`, a whole number of 1 or more. It is the `top_n` of `woe_table`.

### `treatment_settings.woe.edges`

Optional: a mapping of a numeric feature to its bucket edges, two or more numbers, each above the one before, used by the `woe` step in place of the learned ones, so that the owner can make a feature's WoE monotonic. The first bucket takes its lowest edge too, a number below the first edge goes to the first bucket, and one above the last edge to the last. A feature named here that is not a numeric feature stops the experiment.

### `hyperparameters`

A mapping handed to the algorithm unchanged, read against the algorithm's own documentation (for `lightgbm`, the arguments of `LGBMClassifier`). It may not give a seed (`random_state`, `seed` or `random_seed`): the `seed` setting gives it. The WoE model and the IV model take no hyperparameters: give `{}`, or the log says that the ones given were not used. For `lightgbm`, `boosting_type: gbdt`, the default, is gradient boosting and `boosting_type: rf` is random forest, which needs rows or features sampled for each tree (`subsample` below 1 with `subsample_freq` above 0, or `colsample_bytree` below 1).

### `early_stopping_rounds`

Optional, for `lightgbm` gradient boosting: a whole number, 1 or more. Fitting stops once the validation rows' score has not improved for that many trees in a row, and the model keeps the trees up to its best score, so `n_estimators` becomes the most trees it may have. The score is LightGBM's metric, log loss unless the hyperparameters name another `metric`. The log gives the number of trees kept. Early stopping does not apply to a random forest or any boosting type but `gbdt`, nor to another algorithm: the setting is then not used, and the log says so.

### `monotonic`

Optional, for `lightgbm`: a mapping of feature to direction, 1 or -1, such as `{tenure_months: -1}`. LightGBM enforces it, so the predictions move only in that direction as the feature rises, other features held fixed. Each feature must be a listed feature, and a numeric one: a categorical feature cannot be held to a direction. Another algorithm does not use it, and the log says so, so a base file that carries it still works when an ablation changes the algorithm.

### `main_metric`

The metric the log reports on the validation rows: `auc` or `log_loss`.
