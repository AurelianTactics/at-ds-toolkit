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
4. **Learns the treatment steps** from the training rows' features only, in the order the `treatment` setting lists them, each step learning from the rows as the steps before it left them, and applies them to every row (see [Treatment steps](#treatment-steps)).
5. **Fits the algorithm** on the training rows (see [Algorithms](#algorithms)).
6. **Scores every row** and works out the metrics table for each row set and each level of each segment (see [Metrics](#metrics)).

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

So far there is one step:

- **`categories`** (`learn_categories`, `apply_categories`): learns each categorical feature's levels (string, category and boolean columns) from the training rows, every value they hold, most frequent first, and makes the feature a pandas category of exactly those levels, so a level means the same to LightGBM in every row set. A level the training rows never had becomes missing and raises nothing, as does a missing value; LightGBM sends missing values down a branch of their own. Numeric features are left as they are.

The learned values of every step are saved, in order, as one readable `treatment.json` in the record.

## Algorithms

So far there is one algorithm:

- **`lightgbm`**: a LightGBM classifier (`LGBMClassifier`) fitted on the training rows. The `hyperparameters` setting is handed over unchanged, so it reads against LightGBM's own documentation and a new hyperparameter needs no code change; the pipeline adds only the seed, as `random_state`. LightGBM gives the same model for the same data and seed only on one thread in its deterministic mode, so give `n_jobs: 1` and `deterministic: true` (with `force_row_wise: true`) among the hyperparameters, as the demo project does, when the same settings must give the same metrics. `verbose: -1` keeps LightGBM's own messages out of the log.

## Metrics

The metrics table is one long table with a row per row set, segment, level and metric (`metrics_table`), so every number can be found, filtered and checked, and any two experiments compared:

| Column | What it holds |
| --- | --- |
| `row_set` | `training`, `validation` or `test`, in that order |
| `segment`, `level` | the segment's column and level, as text; both `(all rows)` for all the rows of a row set, which come first |
| `metric` | the metric's name, in the order of the list below |
| `value` | the metric's value |
| `n`, `n_positive` | the count of rows, and of positive-class rows, it was worked out on |

Every experiment writes the same metrics, worked out on the predicted chance of the positive class:

| Metric | What it is |
| --- | --- |
| `auc` | The chance that a positive-class row is predicted higher than an other-class row, ties counting half: 0.5 is no better than chance, 1 a perfect ranking. |
| `gini` | `2 * auc - 1`: 0 is no better than chance, 1 a perfect ranking. |
| `ks` | The KS statistic: the largest gap, over every cut-off, between the share of the positive class's rows and the share of the other class's rows predicted at or above it. |
| `log_loss` | The mean of `-ln` of the chance the model gave each row's own class. Lower is better; it punishes a confident wrong prediction hard. |
| `brier_score` | The mean of `(prediction - target) ** 2`. Lower is better. |
| `average_precision` | The area under the precision-recall curve, as scikit-learn works it out: the precision at each prediction, from the highest down, weighted by the rise in recall there. Read it against the baseline, which is what a model no better than chance gets. |
| `baseline` | The target rate of the rows. |
| `mean_prediction` | The mean prediction of the rows. Far from the baseline, the model's chances are not the target rates seen. |
| `precision_at_<t>` | For each threshold `t` the `thresholds` setting names: of the rows predicted at or above `t`, the share of the positive class. Missing when no row is at or above `t`. |
| `recall_at_<t>` | Of the positive class's rows, the share predicted at or above `t`. |

AUC, Gini, KS and average precision say how well the model ranks the rows; log loss, the Brier score and the mean prediction against the baseline say how near its chances are to the target rates. The gap between the training rows and the held-out rows shows overfitting.

Each column the `segments` setting names repeats every metric for each of its levels, in each row set, so the table shows where the model is weak. The column need not be a feature. Its levels follow the level rules, as the EDA tables form them: its 10 most frequent values then `(other)`, or a numeric column's 10 equal-frequency buckets (each of its values, when it has 10 or fewer), then `(missing)`. They are learned once from all the experiment's rows and given to each row set, so a level means the same in every row set, and every row set lists every level, with its rows or none.

A level with fewer rows than `min_segment_rows` (30 unless the settings say), or rows that do not hold both classes, gets every metric missing and raises nothing; its row counts are still shown. All the rows of a row set have no minimum, but rows of a single class get missing metrics there too. The same data and the same settings give the same metrics.

## The record

The record is one folder holding everything the experiment writes about itself:

| File | What it holds |
| --- | --- |
| `settings.yaml` | the resolved settings |
| `metrics.csv` | the metrics table; a level whose text pandas reads as missing, such as an empty text, reads back as it was written with `pd.read_csv(path, keep_default_na=False, na_values={"value": [""]})` |
| `model.pkl` | the fitted model, as one file written with Python's pickle |
| `treatment.json` | the learned values of every treatment step, in order: a list of `{"step": name, "learned": values}` |
| `log.txt` | the log: each row set's row count and target rate, the treatment steps, the fit, and the main metric on the validation rows |

To score new rows, apply the learned values with the treatment step's apply function and predict with the model:

```python
import json, pickle

learned = json.load(open("records/base/treatment.json"))[0]["learned"]
model = pickle.load(open("records/base/model.pkl", "rb"))
predictions = model.predict_proba(pipeline.apply_categories(new_df[settings["features"]], learned))[:, 1]
```
