# The experiment stage

An experiment is one fit and evaluation of a model, described by one experiment settings file and made to try one hypothesis. The experiment stage reads its settings and a table, and writes the experiment's record to a folder.

```python
settings = pipeline.read_settings("projects/customer_churn/experiments/base.yaml")
metrics = pipeline.run_experiment(settings, data_df, "records/base")
```

`run_experiment(settings, df, record_folder)` takes the resolved settings (a plain dict), the table as a pandas DataFrame and the folder to write the record into, and returns the metrics table. It imports no Snowflake: it is the seam the tests run, with no connection. Every setting it reads is on [the settings page](settings.md).

## What it does, in order

1. **Checks the settings** with `check_experiment_settings`. An unknown setting, a missing setting or a value a setting does not allow stops the experiment with one line that names it, before any file is written: a ValueError, or a TypeError for a value of the wrong type, such as a seed written `"7"`. It then checks that the target holds only 0/1 (or True/False) and that the target and every feature are columns of the table.
2. **Makes the record folder** and writes the settings into it. The folder may exist, but only empty: a folder that already holds files stops the experiment, so two records never mix.
3. **Assigns each row to its row set** with `assign_row_sets` (see [Row sets](#row-sets)).
4. **Learns the treatment steps** from the training rows' features only, in the order the `treatment` setting lists them, each step learning from the rows as the steps before it left them and taking its own settings from `treatment_settings`, and applies them to every row (see [Treatment steps](#treatment-steps)).
5. **Fits the algorithm** on the training rows (see [Algorithms](#algorithms)), once it has checked that the algorithm can use the treated features of every row set. An algorithm given a treatment it cannot use stops the experiment with one line, such as logistic regression with a missing value left.
6. **Scores every row** and works out the metrics table for each row set (see [Metrics](#metrics)).

Each step adds a line to the log, which is printed as it is written.

## Row sets

Every row is assigned to the training rows, the validation rows or the test rows by a hash, not a seeded shuffle ([ADR 0004](../adr/0004-rows-are-assigned-to-row-sets-by-a-hash.md)):

- The value of one column, the `key` unless `split.by` names another, is hashed with `split.seed`: the first 16 hex digits of the SHA-256 of the text `"<split seed>|<value>"`, read as a number and divided by 16**16, which gives a number from 0 to 1. The hash does not depend on the machine or the Python session, and a test holds it to values worked out apart from the toolkit.
- A number below `split.test_rate` makes a test row; one below `test_rate + (1 - test_rate) * validation_rate` a validation row; the rest are training rows. So `validation_rate` is a share of the rows that are not test rows: with both rates at 0.2, about 20% of the rows are test rows, 16% validation rows and 64% training rows.
- The same value always lands in the same row set, whatever the order of the rows and whatever other rows are present, so rows added later leave the others where they were, and experiments with the same split share their row sets.
- The value is hashed as its text, so the integer 7 and the text `"7"` land together, and the float `7.0` may not. A key read as integers in one place and as floats in another lands in other row sets.
- The shares are near the rates, not exactly them, and the split is not stratified by the target. With `split.by` naming a column of many rows per value, such as a customer, all of a value's rows land in one row set.
- A missing value in the hashed column stops the experiment with one line.

## Treatment steps

A treatment step is two plain functions: one learns its values from the training rows and returns them as a plain dict, and one applies them to any rows ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)). Which features a step treats follows their dtype. Changing only the validation and test rows leaves every learned value unchanged; a test holds this.

A step's own settings sit under its name in the `treatment_settings` setting, such as `{one_hot: {top_n: 5}}`; a step not given there takes its defaults. So far there are four steps:

- **`categories`** (`learn_categories`, `apply_categories`): learns each categorical feature's levels (string, category and boolean columns) from the training rows, every value they hold, most frequent first, and makes the feature a pandas category of exactly those levels, so a level means the same to LightGBM in every row set. A level the training rows never had becomes missing and raises nothing, as does a missing value; LightGBM sends missing values down a branch of their own. Numeric features are left as they are. It takes no settings.
- **`impute`** (`learn_impute`, `apply_impute`): learns each numeric feature's median (integer and float columns) in the training rows, missing values skipped, and fills the feature's missing values with it in any rows. Learned values: `{feature: median}`. It takes no settings.
- **`scale`** (`learn_scale`, `apply_scale`): learns each numeric feature's mean and standard deviation in the training rows, missing values skipped, and standardises the feature in any rows as (value - mean) / standard deviation, so logistic regression's coefficients can be compared. The standard deviation divides by the row count, as scikit-learn's `StandardScaler` does. A missing value stays missing, and a feature with one value in the training rows stops the experiment, as it has no spread to divide by. Learned values: `{feature: {"mean": ..., "std": ...}}`. It takes no settings.
- **`one_hot`** (`learn_one_hot`, `apply_one_hot`): learns each categorical feature's top levels in the training rows by the EDA level rules, the `top_n` most frequent values (10 unless `treatment_settings.one_hot.top_n` says otherwise), and turns the feature into 0/1 integer columns in its place, named `feature=level`: one per top level, then `feature=(other)` and `feature=(missing)`. Every row has a 1 in the column of its level. A value that is not a top level is `(other)`, and so is a level the training rows never had; a missing value is `(missing)`. Every row set gets the same columns. Learned values: `{feature: [top level, ...]}`. Two top levels with the same text, such as the number 1 and the text `"1"`, stop the experiment, since they would name the same column.

Which features a step treats follows their dtype when the step learns, so the order of the steps matters: `scale` standardises every numeric column it is given, `one_hot`'s 0/1 columns among them, so list `one_hot` after `scale`, as in `[impute, scale, one_hot]`. Each top level and `(other)` and `(missing)` gets a column, so the columns of one feature always add up to 1; logistic regression's penalty keeps that from being a problem, and a column with no 1 in the training rows gets a coefficient of 0.

The learned values of every step are saved, in order, as one readable `treatment.json` in the record.

## Algorithms

So far there are two algorithms:

- **`lightgbm`**: a LightGBM classifier (`LGBMClassifier`) fitted on the training rows. The `hyperparameters` setting is handed over unchanged, so it reads against LightGBM's own documentation and a new hyperparameter needs no code change; the pipeline adds only the seed, as `random_state`. LightGBM gives the same model for the same data and seed only on one thread in its deterministic mode, so give `n_jobs: 1` and `deterministic: true` (with `force_row_wise: true`) among the hyperparameters, as the demo project does, when the same settings must give the same metrics. `verbose: -1` keeps LightGBM's own messages out of the log.
- **`logistic`**: scikit-learn's logistic regression (`LogisticRegression`) fitted on the training rows. The `hyperparameters` setting is handed over unchanged, so it reads against scikit-learn's own documentation; the pipeline adds only the seed, as `random_state`. Logistic regression needs every feature numeric and none missing after the treatment steps, and stops the experiment with one line that names the first feature that is not, and the step to list (`one_hot` for a feature that is not numeric, `impute` for a missing value). The default solver stops after 100 iterations (`max_iter`) and warns when it has not converged, which unscaled features make likely, so list `scale`, and give a larger `max_iter` if it warns (the demo project gives 1000). scikit-learn 1.9 warns that `penalty` is going: give `l1_ratio` and `C` instead. Its coefficients, on the log odds of the positive class, are written to the record as `coefficients.csv`.

## Metrics

The metrics table is one long table with a row per row set, segment and metric (`metrics_table`):

| Column | What it holds |
| --- | --- |
| `row_set` | `training`, `validation` or `test`, in that order |
| `segment`, `level` | the segment's column and level; both `(all rows)` for all the rows of a row set |
| `metric` | `auc` or `log_loss` |
| `value` | the metric's value |
| `n`, `n_positive` | the count of rows, and of positive-class rows, it was worked out on |

So far it holds AUC and log loss for the segment `(all rows)` of each row set. A metric of rows that do not hold both classes is missing, not an error. The same data and the same settings give the same metrics.

## The record

The record is one folder holding everything the experiment writes about itself:

| File | What it holds |
| --- | --- |
| `settings.yaml` | the resolved settings |
| `metrics.csv` | the metrics table |
| `model.pkl` | the fitted model, as one file written with Python's pickle |
| `treatment.json` | the learned values of every treatment step, in order: a list of `{"step": name, "learned": values}` |
| `log.txt` | the log: each row set's row count and target rate, the treatment steps, the fit, and the main metric on the validation rows |
| `coefficients.csv` | logistic regression only: one row for the intercept, named `(intercept)`, then one per feature the model was given, with the columns `feature` and `coefficient` |

To score new rows, apply the learned values with the treatment steps' apply functions, in order, and predict with the model:

```python
import json, pickle

learned = json.load(open("records/base/treatment.json"))[0]["learned"]
model = pickle.load(open("records/base/model.pkl", "rb"))
predictions = model.predict_proba(pipeline.apply_categories(new_df[settings["features"]], learned))[:, 1]
```
