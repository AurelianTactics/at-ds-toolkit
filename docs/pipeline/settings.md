# Settings

Each stage runs from its own yaml settings file. `read_settings(path)` reads a file into a plain dict with PyYAML's safe loader, and one plain function checks it against the known settings of its stage. A setting the check does not know stops the stage with one line that names it, so a typo is never silently ignored, and so does a missing setting that must be given. A test fails if the check accepts a setting that has no entry on this page.

PyYAML reads yaml 1.1: `yes`, `no`, `on` and `off` are booleans, a date such as `2023-01-01` is a date, and a number in exponent form needs a dot to be a number (`1.0e-3`, not `1e-3`, which is text).

## Experiment settings

`check_experiment_settings(settings)` checks an experiment's resolved settings; [the experiment stage](experiment.md) runs it first. Every setting below must be given, but for `date`, `split.by`, `early_stopping_rounds` and `monotonic`, and the settings of the `split` section hang on its `method`: each entry says which method takes it, and a setting of the other method, such as `test_rate` with `method: dates`, stops the experiment as an unknown setting does. A setting of the wrong type, such as a seed written `"7"`, raises a TypeError; any other fault a ValueError. The demo project's settings file, `projects/customer_churn/experiments/base.yaml`, gives them all.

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

### `date`

The column that holds each row's date: a datetime64 column, with or without a time of day. A split by dates (`split.method: dates`) reads it and must be given it; otherwise it may be left out.

### `features`

The columns the model is fitted on, as a list of one or more column names. Each must be a column of the table.

### `seed`

The experiment's seed, a whole number, handed to the algorithm (LightGBM's `random_state`). It is apart from `split.seed`, so changing it changes the fit and keeps the row sets.

### `split`

The section that says how the rows are assigned to the training, validation and test rows (see [Row sets](experiment.md#row-sets)). A mapping of the settings below.

A split by dates gives a date range for the training rows and one for the test rows, and the validation rows either their own range or, with `validation: sample`, a share of the rows of the training range:

```yaml
date: signup_date
split:
  method: dates
  train: [2023-01-01, 2023-06-30]
  test: [2023-08-01, 2023-08-31]
  validation: [2023-07-01, 2023-07-31]   # or: sample, with seed and validation_rate
```

### `split.method`

How the rows are split: `random`, each row by a hash of one column's value, or `dates`, each row by its date in the `date` column (see [Row sets](experiment.md#row-sets)).

### `split.seed`

The split's seed, a whole number, hashed with each value. Changing it changes every row set. With `method: random`; with `method: dates` only when `validation` is `sample`, as the hash samples the validation rows then.

### `split.by`

The column whose value is hashed, such as a customer, so that all the rows of one customer land in the same row set. Optional: without it, the `key` is hashed. A missing value in it stops the experiment. With `method: random`, or with `method: dates` when `validation` is `sample`.

### `split.test_rate`

With `method: random`: the share of all rows that are test rows, a number above 0 and below 1. The share is near it, not exactly it.

### `split.validation_rate`

A number above 0 and below 1. With `method: random`, the share of the rows that are not test rows that are validation rows: with `test_rate: 0.2` and `validation_rate: 0.25`, about 20% of the rows are test rows, 20% validation rows and 60% training rows. With `method: dates` and `validation: sample`, the share of the rows of the training range that are validation rows. Either way the share is near it, not exactly it.

### `split.train`

With `method: dates`: the date range of the training rows, a list of its first and last day, such as `[2023-01-01, 2023-06-30]`. A range includes both of its ends, whatever the time of day of a row's date. The days are written as dates, unquoted, so that PyYAML reads them as dates; the last may not come before the first.

### `split.test`

With `method: dates`: the date range of the test rows, written as `split.train` is. It may not share a day with another range.

### `split.validation`

With `method: dates`: the date range of the validation rows, written as `split.train` is, or the word `sample`. With `sample`, the rows of the training range are hashed as the random split hashes rows, by `split.by` or the key with `split.seed`, and `validation_rate` of them become validation rows; `seed` and `validation_rate` must then be given. Ranges that share a day stop the experiment with one line that names them, so a row is never in two row sets.

### `algorithm`

The algorithm fitted. So far only `lightgbm` (see [Algorithms](experiment.md#algorithms)).

### `treatment`

The treatment steps, by name, in the order they are learned and applied: a list, which may be empty. So far only `categories` (see [Treatment steps](experiment.md#treatment-steps)).

### `hyperparameters`

A mapping handed to the algorithm unchanged, read against the algorithm's own documentation (for `lightgbm`, the arguments of `LGBMClassifier`). It may not give a seed (`random_state`, `seed` or `random_seed`): the `seed` setting gives it. For `lightgbm`, `boosting_type: gbdt`, the default, is gradient boosting and `boosting_type: rf` is random forest, which needs rows or features sampled for each tree (`subsample` below 1 with `subsample_freq` above 0, or `colsample_bytree` below 1).

### `early_stopping_rounds`

Optional, for `lightgbm` gradient boosting: a whole number, 1 or more. Fitting stops once the validation rows' score has not improved for that many trees in a row, and the model keeps the trees up to its best score, so `n_estimators` becomes the most trees it may have. The score is LightGBM's metric, log loss unless the hyperparameters name another `metric`. The log gives the number of trees kept. Early stopping does not apply to a random forest or any boosting type but `gbdt`, nor to another algorithm: the setting is then not used, and the log says so.

### `monotonic`

Optional, for `lightgbm`: a mapping of feature to direction, 1 or -1, such as `{tenure_months: -1}`. LightGBM enforces it, so the predictions move only in that direction as the feature rises, other features held fixed. Each feature must be a listed feature, and a numeric one: a categorical feature cannot be held to a direction. Another algorithm does not use it, and the log says so, so a base file that carries it still works when an ablation changes the algorithm.

### `main_metric`

The metric the log reports on the validation rows: `auc` or `log_loss`.
