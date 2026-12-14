# Settings

Each stage runs from its own yaml settings file. `read_settings(path)` reads a file into a plain dict with PyYAML's safe loader, and one plain function checks it against the known settings of its stage. A setting the check does not know stops the stage with one line that names it, so a typo is never silently ignored, and so does a missing setting that must be given. A test fails if the check accepts a setting that has no entry on this page.

PyYAML reads yaml 1.1: `yes`, `no`, `on` and `off` are booleans, a date such as `2023-01-01` is a date, and a number in exponent form needs a dot to be a number (`1.0e-3`, not `1e-3`, which is text).

## Experiment settings

`check_experiment_settings(settings)` checks an experiment's resolved settings; [the experiment stage](experiment.md) runs it first. Every setting below must be given, but for `split.by`, `segments`, `min_segment_rows` and `thresholds`, whose entries say what is done without them. A setting of the wrong type, such as a seed written `"7"`, raises a TypeError; any other fault a ValueError. The demo project's settings file, `projects/customer_churn/experiments/base.yaml`, gives them all.

```yaml
table: CUSTOMER_CHURN
target: churned
key: customer_id
features: [plan, autopay, tenure_months, income]
segments: [plan]

seed: 7
split:
  method: random
  seed: 11
  test_rate: 0.2          # share of all rows
  validation_rate: 0.25   # share of the rows that are not test rows

algorithm: lightgbm
treatment: [categories]
hyperparameters: {n_estimators: 200, learning_rate: 0.05, n_jobs: 1, deterministic: true, force_row_wise: true, verbose: -1}
thresholds: [0.5]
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

The algorithm fitted. So far only `lightgbm` (see [Algorithms](experiment.md#algorithms)).

### `treatment`

The treatment steps, by name, in the order they are learned and applied: a list, which may be empty. So far only `categories` (see [Treatment steps](experiment.md#treatment-steps)).

### `hyperparameters`

A mapping handed to the algorithm unchanged, read against the algorithm's own documentation (for `lightgbm`, the arguments of `LGBMClassifier`). It may not give a seed (`random_state`, `seed` or `random_seed`): the `seed` setting gives it.

### `segments`

The columns whose levels the metrics are repeated for, as a list of column names, which need not be features (see [Metrics](experiment.md#metrics)). Each must be a column of the table. A numeric column is bucketed by the level rules. Optional: without it, or with `[]`, the metrics are only those of all the rows of each row set.

### `min_segment_rows`

The fewest rows a level of a segment needs for its metrics: a whole number, 1 or more. A level with fewer rows gets missing metrics, and its row count is still shown. Optional: without it, 30. All the rows of a row set have no minimum.

### `thresholds`

The thresholds to give precision and recall at, as a list of numbers above 0 and below 1, none named twice. A row is predicted to be of the positive class when its prediction is at or above the threshold. Each adds the metrics `precision_at_<threshold>` and `recall_at_<threshold>`, such as `precision_at_0.5`. Optional: without it, or with `[]`, there are none.

### `main_metric`

The metric the log reports on all the validation rows: one of the metrics table's metrics, `auc`, `gini`, `ks`, `log_loss`, `brier_score`, `average_precision`, `baseline` or `mean_prediction`, or precision or recall at a threshold the `thresholds` setting names, such as `precision_at_0.5`. Any other value stops the experiment with one line.
