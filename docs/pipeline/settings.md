# Settings

Each stage runs from its own yaml settings file. `read_settings(path)` reads a file into a plain dict with PyYAML's safe loader, and one plain function checks it against the known settings of its stage. A setting the check does not know stops the stage with one line that names it, so a typo is never silently ignored, and so does a missing setting that must be given. A test fails if the check accepts a setting that has no entry on this page.

PyYAML reads yaml 1.1: `yes`, `no`, `on` and `off` are booleans, a date such as `2023-01-01` is a date, and a number in exponent form needs a dot to be a number (`1.0e-3`, not `1e-3`, which is text).

## Experiment settings

`check_experiment_settings(settings)` checks an experiment's resolved settings; [the experiment stage](experiment.md) runs it first. Every setting below must be given, but for `split.by`, `treatment_settings` and the settings within it. A setting of the wrong type, such as a seed written `"7"`, raises a TypeError; any other fault a ValueError. The demo project's settings file, `projects/customer_churn/experiments/base.yaml`, gives them all.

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

The experiment's seed, a whole number, handed to the algorithm (the `random_state` of LightGBM and of logistic regression). It is apart from `split.seed`, so changing it changes the fit and keeps the row sets.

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

The algorithm fitted: `lightgbm` or `logistic` (see [Algorithms](experiment.md#algorithms)). Logistic regression needs every feature numeric and none missing after the treatment steps, so its treatment usually lists `impute`, `scale` and `one_hot`.

### `treatment`

The treatment steps, by name, in the order they are learned and applied: a list, which may be empty, of `categories`, `impute`, `scale` and `one_hot` (see [Treatment steps](experiment.md#treatment-steps)). The order matters: `scale` standardises every numeric column it is given, so list `one_hot` after it, or its 0/1 columns are standardised too.

### `treatment_settings`

Optional. The treatment steps' own settings, each under the step's name: a mapping such as `{one_hot: {top_n: 5}}`. A step that is not given here takes its defaults. Settings may be given for a step the `treatment` does not list, so a base file can carry them for its ablations; they are then not used. So far only `one_hot` has settings.

### `treatment_settings.one_hot.top_n`

Optional, 10 by default. The number of top levels of each categorical feature that the `one_hot` step gives a 0/1 column of its own, a whole number of 1 or more. Every other level shares the `(other)` column.

### `hyperparameters`

A mapping handed to the algorithm unchanged, read against the algorithm's own documentation (for `lightgbm`, the arguments of `LGBMClassifier`; for `logistic`, those of scikit-learn's `LogisticRegression`). It may not give a seed (`random_state`, `seed` or `random_seed`): the `seed` setting gives it. scikit-learn 1.9 warns that `penalty` is going: give `l1_ratio` (0 for L2, 1 for L1) and `C` instead.

### `main_metric`

The metric the log reports on the validation rows: `auc` or `log_loss`.
