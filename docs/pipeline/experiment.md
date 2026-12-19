# The experiment stage

An experiment is one fit and evaluation of a model, described by one experiment settings file and made to try one hypothesis. The experiment stage reads its settings and a table, and writes the experiment's record to a folder.

```python
settings = pipeline.resolve_experiment_settings("projects/customer_churn/experiments/base.yaml")
metrics = pipeline.run_experiment(settings, data_df, "records/base")
```

`resolve_experiment_settings(path)` reads an experiment settings file and, when it names a base file, lays its settings over the base's, so an ablation holds only its hypothesis and what differs (see [Base files and overrides](settings.md#base-files-and-overrides)); it then checks them and fills in every default (see [Resolving, checking and filling](settings.md#resolving-checking-and-filling)). `run_experiment(settings, df, record_folder, git_commit=None, tuner=random_search)` takes the resolved settings, or settings written in code (a plain dict), the table as a pandas DataFrame and the folder to write the record into, and returns the metrics table. `git_commit` is the commit of the code the experiment runs, written into the record's [run facts](#the-run-facts); it is passed in because a job has no git repository to read it from. `tuner` is the function that tunes an experiment with a `tune` section (see [Tuning](#tuning)). It imports no Snowflake: it is the seam the tests run, with no connection. Every setting it reads is on [the settings page](settings.md).

## What it does, in order

1. **Checks the settings** with `check_experiment_settings`. An unknown setting, a missing setting or a value a setting does not allow stops the experiment with one line that names it, before any file is written: a ValueError, or a TypeError for a value of the wrong type, such as a seed written `"7"`. It then fills in the default of each setting left out that has one (`fill_experiment_defaults`), so settings written in code, such as a test's or a notebook's, get their defaults, and resolved settings pass through unchanged; every step after reads each setting plainly. It then checks the table: the target, the key and the listed features (see [Checks before fitting](#checks-before-fitting)).
2. **Makes the record folder** and writes the settings, their defaults filled, into it. The folder may exist, but only empty: a folder that already holds files stops the experiment, so two records never mix.
3. **Assigns each row to its row set** with `assign_row_sets` (see [Row sets](#row-sets)), and logs each row set's row count. With a split by dates, the rows in no date range and the rows with a missing date are left out of everything after, and counted in the log. It then checks the row sets and the training rows' features (see [Checks before fitting](#checks-before-fitting)).
4. **Learns the treatment steps** from the training rows only (their features, and for the `woe` step their target too), in the order the `treatment` setting lists them, each step learning from the rows as the steps before it left them and taking its own settings from `treatment_settings`, and applies them to every row (see [Treatment steps](#treatment-steps)). It then checks that the algorithm can use the treated features of every row set: an algorithm given a treatment it cannot use stops the experiment with one line, such as logistic regression with a missing value left.
5. **Tunes the hyperparameters**, when the settings have a `tune` section: runs the trials on the training and validation rows (see [Tuning](#tuning)).
6. **Fits the algorithm** on the training rows (see [Algorithms](#algorithms)), with the best trial's hyperparameters when it was tuned.
7. **Calibrates the model**, with `calibrate` on: wraps the fitted model in scikit-learn's `CalibratedClassifierCV`, fitted on the validation rows, and that calibrated model is the model from then on (see [Calibration](#calibration)).
8. **Saves the model and scores every row with it**: the calibrated model with `calibrate` on, and the fitted model with it off. The model is saved as `model.pkl`, or for the WoE model and the IV model, which are never calibrated, as their readable tables, `model.json`.
9. **Works out the metrics table** for each row set and each level of each segment, of the model's predictions: the calibrated model's when calibration is on (see [Metrics](#metrics)), and writes it as `metrics.csv`, then its key metrics as `metrics_key.csv` (see [Key metrics](#key-metrics)).
10. **Writes the evaluation tables and plots**: the lift and calibration tables by decile for each row set, the top shares table and the confusion matrix for each row set, the importance table on the test rows, and the plots (see [Evaluation tables and plots](#evaluation-tables-and-plots)); for LightGBM, its built-in importance too (see [LightGBM's built-in importance](#lightgbms-built-in-importance)).

Steps 3 to 7 add lines to the log. It then ends with the lift table of the test rows and one line with the main metric on the test rows and on the validation rows (see [Reading the results on the test rows](#reading-the-results-on-the-test-rows)); when an output of the evaluation failed, a line for each and their count follow them (see [What stops an experiment and what does not](#what-stops-an-experiment-and-what-does-not)). Each line is printed as it is written.

## What stops an experiment and what does not

**Up to the scoring of the rows, any error stops the experiment**, as it always has: a fault in the settings, a [check before fitting](#checks-before-fitting) (a row set with a single class among them), learning the treatment steps, a tuning trial that cannot be scored, fitting, scoring the rows and calibration. Run alone, the experiment raises the error; in an [experiment batch](batch.md#a-failed-experiment), the experiment is failed and the batch moves on.

**Once the model is fitted and every row scored, a metric, table or plot that raises does not stop the experiment** (steps 9 and 10). It is left out, and every other output is still worked out and written, so the experiment ends as finished:

- **A metric that fails** is missing in the metrics table for the groups of rows it failed on: each row set and segment's level is a group. Every other metric of those rows, and every other group, is still given.
- **A table or plot that fails** is not written. A plot drawn from a table that failed is not written either: `lift_by_decile.png` and `cumulative_gains.png` from `lift_by_decile.csv`, `calibration_by_decile.png` from `calibration_by_decile.csv`, `importance.png` from `importance.csv` and `lightgbm_importance.png` from `lightgbm_importance.csv`. Every other table and plot is.
- **It is never silent.** After the main metric, the log has one line per output that failed, naming it and giving the first line of its error, as in `Failed and left out: roc.png: ValueError: ...`. A metric is named as in `metric brier_score`, and one that failed on several groups of rows gets one line that counts them, as in `Failed and left out: metric brier_score on 11 groups of rows: ...`, with the first group's error. The last line of the log counts the outputs that failed, and the full tracebacks are in the record's `failed_outputs.txt`, each after a line naming its output. With no failure there is no such line and no such file.
- **A metric missing by rule is not a failure** and gets no line: rows that do not hold both classes, a segment's level below `min_segment_rows`, precision at a threshold no row reaches (F1 there is 0), and the lift and capture rate of a top share that holds more rows than it asks for.
- **The metrics table as a whole** is worked out and written as one output too, named `metrics.csv`. When it raises outside a single metric, such as in learning a segment's levels, or as it is written, `metrics.csv` is not written and the log has its line, as for a table; the main metric is then missing, as below, and no metric is logged to the experiment's run.
- **The key metrics table** is one output too, named `metrics_key.csv`, written after `metrics.csv`. It is not written when the metrics table failed; when it raises itself, it is not written, the log has its line, and every other output is still written.
- **When the main metric is missing**, the log says so, as in `auc on the test rows: missing, on the validation rows: missing (the main metric).`; a batch's [closing table](batch.md#the-closing-table) has the experiment `finished` with its values missing, and the [comparison table](comparison.md) puts the run last. When the lift table failed, the log has no lift table before the main metric.

An interrupt, such as Ctrl+C, still stops the experiment wherever it is.

In code, the failure handling lives in one module, `evaluation_record.py`, whose one public function, `write_evaluation`, writes the whole evaluation part of the record (steps 9 and 10): the metrics table, the key metrics table, the evaluation tables and their plots, LightGBM's built-in importance, and the log's lift table of the test rows, main metric line and list of the outputs that failed. `run_experiment` calls it once, after calibration, and names no evaluation table, plot or failure. `write_evaluation` makes the list of failures, fills it, logs it and writes `failed_outputs.txt`; the list never leaves it. It returns the metrics table, or None when the metrics table failed. `evaluation.py` works out the metrics and the evaluation tables and writes nothing; `evaluation_record.py` writes them, the plots and the log lines into the record.

Each output is worked out through one plain function of `evaluation.py`, `try_output(name, work_out, failures)`: it calls `work_out`, a function that takes no arguments, and returns what it returns; when that raises, it adds the output's name, the error and its traceback to the list `failures` and returns None. A new metric, table or plot of the evaluation goes through it too, in `evaluation_record.py`, named as the log names it: a table or plot by its file name, a metric as `metric <name>`. Called with `failures` None, as a table function called alone in a notebook calls it, the error is raised as it would be without it.

`write_evaluation` calls the functions that can make one output fail alone through the module that does the work, so that a test can make that output fail by replacing the function there: the metrics table, the key metrics table (`evaluation.key_metrics_table`) and each evaluation table (as in `evaluation.lift_table`), each plot (as in `plots.roc_plot`), LightGBM's built-in importance table (`lightgbm_model.lightgbm_importance_table`) and the writing of the metrics table (`record.write_metrics`). The functions that write a table's or a plot's file, `failed_outputs.txt` and the log lines (`write_table`, `write_plot`, `write_failed_outputs` and `log_line`) are imported by name, and no test makes them fail. The tests that check an output fails alone call `write_evaluation` directly on hand-built scored rows, and make one output fail by replacing its function in that module.

## Checks before fitting

Before anything is fitted, the experiment checks its data. Each check stops it with a ValueError of one line that names the column or the row set at fault, so a fault in the data is found before any time is spent and before any metric is worked out on nothing. They run in this order, and the first fault stops the experiment.

Before the record folder is made, on the whole table (`check_table`):

| Check | The line it stops with |
| --- | --- |
| The target is a column of the table. | `Column 'churned' is not in the DataFrame.` |
| The target holds only 0/1 integers or True/False, the toolkit's target rules. | `Target 'churned' must hold only 0/1 integers or True/False.` |
| The target has no missing values. | `Target 'churned' has 2 missing values.` |
| The key is a column of the table. | `Column 'customer_id' is not in the DataFrame.` |
| The key has no duplicate key, a value that more than one row has. Missing values of the key are left out; when the key is the column the split hashes, a missing value stops the split. | `Key 'customer_id' has 16 duplicate keys.` |
| The key is not among the features, nor among the segments, so that its values are never written into the record as levels ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). | `Key 'customer_id' is among the features: the key is never a feature.` or `Key 'customer_id' is among the segments: the key is never a segment.` |
| Every listed feature is a column of the table. The line names every one that is not. | `Features not in the DataFrame: 'plan', 'income'.` |
| Every column the `segments` setting names is a column of the table (checked just after `check_table`). | `Column 'region' is not in the DataFrame.` |

After the row sets are assigned and their row counts logged (`check_row_sets`):

| Check | The line it stops with |
| --- | --- |
| Every row set has rows, and its target holds both classes. The line names the first row set at fault, in the order test, training, validation, and the one class it holds. | `Row set 'test' has no rows.` or `Row set 'validation' holds a single class, 0: it needs both.` |
| No listed feature is a constant column in the training rows: a single distinct non-missing value. The line names every one that is. A feature constant only in the held-out rows is fitted on. | `Features that are constant columns in the training rows: 'country', 'data_version'.` |

### No error quotes a value

No error of the toolkit quotes a value of the data: an error about the rows gives a count or a column name, never a value, so no value reaches the log, the record or the terminal through one ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). So the duplicate key error gives the number of duplicate keys and not one of them, and the errors about a level, such as two levels with the same text, name the feature and not the level's text. An error may name a setting's value, a column, a file or a table, which are not values of the data. A test raises each error about the rows on rows that hold a marker value and checks that the message does not hold it. Two errors quote text the toolkit fixes, not a value the rows could hide anything in: a row set that holds a single class names it, 0 or 1, and a value whose text is one of the toolkit's own labels, such as `(other)`, is named by that label.

The one gap: an error raised by a library inside a project's function, such as a pandas error in a treatment function of the pull or a feature function, may quote a value. It reaches the job's log, and the record's `traceback.txt` when it stops an experiment. The toolkit does not hide it, as a failed job would then be too hard to fix. The same holds for an error a library raises inside a step of the toolkit, such as one in `failed_outputs.txt`.

## Row sets

`split.method` says how the rows are assigned to the training rows, the validation rows and the test rows: `random`, by a hash, or `dates`, by each row's date ([ADR 0004](../adr/0004-rows-are-assigned-to-row-sets-by-a-hash.md)). `assign_row_sets(df, split, key, date=None)` returns each row's row set.

### The random split

With `method: random`, every row is assigned by a hash, not a seeded shuffle:

- The value of one column, the `key` unless `split.by` names another, is hashed with `split.seed`: the first 16 hex digits of the SHA-256 of the text `"<split seed>|<value>"`, read as a number and divided by 16**16, which gives a number from 0 to 1. The hash does not depend on the machine or the Python session, and a test holds it to values worked out apart from the toolkit.
- A number below `split.test_rate` makes a test row; one below `test_rate + (1 - test_rate) * validation_rate` a validation row; the rest are training rows. So `validation_rate` is a share of the rows that are not test rows: with both rates at 0.2, about 20% of the rows are test rows, 16% validation rows and 64% training rows.
- The same value always lands in the same row set, whatever the order of the rows and whatever other rows are present, so rows added later leave the others where they were, and experiments with the same split share their row sets.
- The value is hashed as its text, so the integer 7 and the text `"7"` land together, and the float `7.0` may not. A key read as integers in one place and as floats in another lands in other row sets. A column of dtype `category`, as `downcast` makes of a string column, is hashed as its values, so its rows land where the same values held as plain values would.
- The shares are near the rates, not exactly them, and the split is not stratified by the target. With `split.by` naming a column of many rows per value, such as a customer, all of a value's rows land in one row set.
- A missing value in the hashed column stops the experiment with one line.

### The split by dates

With `method: dates`, a model is tested on a later period: each row is assigned by its day in the column the `date` setting names, which must be a datetime64 column with no time zone.

- A row whose day falls in the `split.train` range is a training row, and one in the `split.test` range a test row. A range is a list of its first and last day, and includes both: a row at 23:59 on the last day is in it.
- `split.validation` is a third range, or the word `sample`. With `sample`, the rows of the training range are hashed as the random split hashes rows, by `split.by` or the key with `split.seed`, and a hash number below `split.validation_rate` makes a validation row; the rest stay training rows. So the validation rows come from the same period as the training rows, and the test rows alone from a later one.
- A row in no range, or with a missing date, is left out: `assign_row_sets` gives it the row set None, and the experiment drops it before anything is learned or fitted. The log counts the rows left out, those outside every range and those with a missing date.
- Ranges that share a day stop the experiment with one line that names them, so a row is never in two row sets. So does a setting of the random split, such as `test_rate`, as an unknown setting does.

## Treatment steps

A treatment step is two plain functions: one learns its values from the training rows and returns them as a plain dict, and one applies them to any rows ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)). Which features a step treats follows their dtype. Changing only the validation and test rows leaves every learned value unchanged; a test holds this.

A step's own settings sit under its name in the `treatment_settings` setting, such as `{one_hot: {top_n: 5}}`; a step not given there takes its defaults. There are five steps:

- **`categories`** (`learn_categories`, `apply_categories`): learns each categorical feature's levels (string, category and boolean columns) from the training rows, every value they hold, most frequent first, and makes the feature a pandas category of those levels' text, then `(other)`, so a level means the same to LightGBM in every row set. Each value becomes its text too, so a boolean feature's categories are `"True"` and `"False"`: the Snowflake Model Registry takes a category column only when its categories are text ([register](register.md)). LightGBM reads a category by its place among the categories, which the text does not change. A level the training rows never had becomes `(other)`, a category LightGBM knows, and raises nothing; a missing value stays missing, and LightGBM sends missing values down a branch of their own. A training value whose text is one of the labels of the level rules, such as `(other)`, stops the experiment, as do two levels with the same text, such as the number 1 and the text `"1"`, which would be one category. Numeric features are left as they are. It takes no settings.
- **`impute`** (`learn_impute`, `apply_impute`): learns each numeric feature's median (integer and float columns) in the training rows, missing values skipped, and fills the feature's missing values with it in any rows. Learned values: `{feature: median}`. It takes no settings.
- **`scale`** (`learn_scale`, `apply_scale`): learns each numeric feature's mean and standard deviation in the training rows, missing values skipped, and standardises the feature in any rows as (value - mean) / standard deviation, so logistic regression's coefficients can be compared. The standard deviation divides by the row count, as scikit-learn's `StandardScaler` does. A missing value stays missing, and a feature with one value in the training rows stops the experiment, as it has no spread to divide by. It skips the 0/1 columns of a `one_hot` step listed before it, top levels, `(other)` and `(missing)` alike, and leaves them as they were: they are often all 0 in the training rows, and are not standardised. Learned values: `{feature: {"mean": ..., "std": ...}}`, the numeric features only, not the `one_hot` step's columns. It takes no settings.
- **`one_hot`** (`learn_one_hot`, `apply_one_hot`): learns each categorical feature's top levels in the training rows by the EDA level rules, the `top_n` most frequent values (10 unless `treatment_settings.one_hot.top_n` says otherwise), and turns the feature into 0/1 integer columns in its place: one per top level, named `feature_level` with the level's text in lower case and any character but a letter, a digit or an underscore made an underscore (`plan_basic`, `tenure_band_1_2_years` for `1-2 Years`), then `feature__other` and `feature__missing`, with two underscores so a level named other keeps its own column. Every name is a plain Snowflake name when the feature's own name is one, as the Snowflake Model Registry needs of a model's features ([register](register.md)). Every row has a 1 in the column of its level. A value that is not a top level is `(other)`, and so is a level the training rows never had; a missing value is `(missing)`. Every row set gets the same columns. Learned values: `{feature: [top level, ...]}`. A column name the step would give twice, with case ignored as Snowflake ignores it, stops the experiment with one line naming both, a level's column by its feature and not by the level's text, as in `The one_hot step would give two columns the same name, with case ignored: a level of 'plan' and the column 'plan_basic'.`: two top levels with the same text, such as the number 1 and the text `"1"`, or that differ only in case, such as `Basic` and `basic`; a level's column and another column of that name; or the columns of two features, such as the level `c` of `a_b` and the level `b_c` of `a`.
- **`woe`** (`learn_woe`, `apply_woe`): replaces every feature with the weight of evidence (WoE) of the row's level, so a model is fitted on the same WoE that `woe_table` shows. It learns from the training rows' target as well as their features.
  - **Levels** follow the EDA level rules, learned from the training rows: a numeric feature's equal-frequency buckets, or each of its values when it has no more distinct values than buckets; any other feature's top levels; then `(other)` and `(missing)` when the training rows have them. `treatment_settings.woe` may set `n_buckets` and `top_n` (10 each when not given) and give a numeric feature's bucket edges, used in place of the learned ones, so that the owner can make its WoE monotonic. Two levels with the same text, such as the number 1 and the text `"1"`, stop the experiment with one line naming the feature and the text, since each level's WoE is kept by its text and they would share one.
  - **WoE** is worked out as `woe_table` works it out, the half-row rule included: a level where one class has no rows gets half a row added to both its counts. A test holds the learned WoE equal to `woe_table` on the training rows. WoE above 0 leans towards the positive class.
  - **Rows** are given their level by the same rules: a value that is not a learned top level or value is `(other)`, a missing value `(missing)`, and a number outside the bucket edges goes to the nearest end bucket. A level the training rows never had gets the WoE of `(other)` when the feature has that level, and 0, no evidence, when it has not; so does an empty bucket, which has no WoE.
  - **Learned values** hold, for each feature, its levels as the level rules hold them (`rule` names the rule that made them: `categorical` with its `top` levels, `values` with a numeric feature's distinct values, or `buckets` with its bucket `edges`), the WoE of each level by its text, and the feature's information value (IV), the sum of its levels' IV parts.

```json
{"step": "woe", "learned": {
  "tenure_months": {
    "levels": {"rule": "buckets", "edges": [0.0, 6.0, 12.0, 24.0, 48.0, 72.0]},
    "woe": {"(-0.001, 6.0]": 0.393, "(6.0, 12.0]": 0.214, "(12.0, 24.0]": -0.124, "(24.0, 48.0]": -0.597, "(48.0, 72.0]": -1.929},
    "iv": 0.253
  }
}}
```

Which features `categories`, `impute`, `scale` and `one_hot` treat follows their dtype when the step learns, and `woe` treats every column it is given, so the order of the steps can matter. `scale` skips the `one_hot` step's 0/1 columns, so `[impute, scale, one_hot]` and `[impute, one_hot, scale]` give the same treated rows. Each top level and `(other)` and `(missing)` gets a column, so the columns of one feature always add up to 1; logistic regression's penalty keeps that from being a problem, and a column with no 1 in the training rows gets a coefficient of 0.

The learned values of every step are saved, in order, as one readable `treatment.json` in the record.

## Algorithms

There are five algorithms:

- **`lightgbm`**: a LightGBM classifier (`LGBMClassifier`) fitted on the training rows. The `hyperparameters` setting is handed over unchanged, so it reads against LightGBM's own documentation and a new hyperparameter needs no code change; the pipeline adds only the seed, as `random_state`. LightGBM gives the same model for the same data and seed only on one thread in its deterministic mode, so give `n_jobs: 1` and `deterministic: true` (with `force_row_wise: true`) among the hyperparameters, as the demo project does, when the same settings must give the same metrics. `verbose: -1` keeps LightGBM's own messages out of the log.
- **`logistic`**: scikit-learn's logistic regression (`LogisticRegression`) fitted on the training rows. The `hyperparameters` setting is handed over unchanged, so it reads against scikit-learn's own documentation; the pipeline adds only the seed, as `random_state`. Logistic regression needs every feature numeric and none missing after the treatment steps, and stops the experiment with one line that names the first feature that is not, and the step to list (`one_hot` for a feature that is not numeric, `impute` for a missing value). The default solver stops after 100 iterations (`max_iter`) and warns when it has not converged, which unscaled features make likely, so list `scale`, and give a larger `max_iter` if it warns (the demo project gives 1000). scikit-learn 1.9 warns that `penalty` is going: give `l1_ratio` and `C` instead. Its coefficients, on the log odds of the positive class, are written to the record as `coefficients.csv`.
- **`woe`**, the WoE model: a row's score is the log odds of the baseline, ln(baseline / (1 - baseline)) with the baseline the target rate of the training rows, plus the sum of the row's WoE over the features. WoE above 0 leans towards the positive class, so the score is the log odds of the positive class, and the row's chance of the positive class is 1 / (1 + e^-score). Nothing is fitted beyond the `woe` step's tables, so a score can be checked by hand; a test does so for one row.
- **`iv`**, the IV model: the same sum, with each feature's WoE multiplied by that feature's share of the total IV (its IV over the sum of every feature's IV), so the features that separate the classes better count for more. When no feature has any IV, every WoE is 0 too, and every weight is 0.
- **`scorecard`**: scikit-learn's logistic regression fitted on the features as the `woe` step leaves them, written out as points for each level of each feature, so that the model can be read as a table (see [The scorecard's points](#the-scorecards-points)). The `hyperparameters` setting is handed over unchanged, as for `logistic`, and the pipeline adds only the seed; unlike the WoE model and the IV model, it can be tuned. Its coefficients are written to the record as `coefficients.csv`, and its points as `points.csv`.

The WoE model, the IV model and the scorecard need the `woe` treatment step, as the last of the `treatment` steps, so that the features they use are the WoE that step gives; without it, the experiment stops with one line before any file is written. The WoE model and the IV model take no hyperparameters: give `hyperparameters: {}`, or the log says that the ones given were not used.

**The WoE model and the IV model treat the features as independent.** Each feature's WoE is the evidence it gives alone, and the two models add the evidence up as if no feature told anything another one already told. When features are correlated, as `device_os` and `app_version` are in the demo data (they are missing together), the same evidence is counted more than once, so the chances are too extreme: too near 0 or 1, though the ranking of the rows can still be good. Read their log loss with that in mind, and use them as baselines that can be checked by hand, not as calibrated models.

### The scorecard's points

The three settings of the `scorecard` section scale the points (see [`scorecard`](settings.md#scorecard)): `base_points`, the score of a row at `base_odds`, and `points_to_double_odds`, the points added each time the odds double. **The odds are those of the other class against the positive class, so more points mean the positive class is less likely**: with the demo project's settings, a customer at odds of 50 to 1 of staying scores 600, one at 100 to 1 scores 620, and one at 25 to 1, likelier to churn, scores 580.

- **A row's score** is offset + factor * ln(odds), with factor = `points_to_double_odds` / ln(2) and offset = `base_points` - factor * ln(`base_odds`). The log odds of the other class are minus the logistic regression's log odds of the positive class, the intercept plus the sum of each feature's coefficient times the row's WoE.
- **A level's points** are the score's base, offset - factor * intercept, shared evenly over the features, less factor * the feature's coefficient * the level's WoE. So the points of a row's levels, one for each feature, add up to its score, exactly: the points table is the model, not an approximation of it, and the points are not rounded. A test holds this for every row, and holds that a row at the base odds gets the base points and that doubling its odds adds `points_to_double_odds`.
- **`points.csv`** has a row for each level of each feature, in the features' order and each feature's levels in their learned order, with the columns `feature`, `level`, `woe` (the WoE the `woe` step gives the level's rows) and `points`. A level with no WoE, an empty bucket, gets the WoE the `woe` step gives it: that of `(other)`, or 0. A feature whose training rows had no `(other)` level gets an `(other)` row with WoE 0, last, as a level the training rows never had gets no evidence, and one whose training rows had no missing value gets a `(missing)` row after it, with the WoE the `woe` step gives a missing value: that of `(other)`, or 0. So every row's levels, a missing value among them, are in the table, and its points add up to its score.

Four rows of the demo project's `points.csv`, rounded here: the shortest tenures, the likeliest to churn, get the fewest points.

```
feature,level,woe,points
tenure_months,"(-0.001, 6.0]",0.393,35.545
tenure_months,"(48.0, 72.0]",-1.929,105.757
tenure_months,(other),0.0,47.422
channel_and_offer,"web, discount",-1.47,90.17
```

A coefficient on WoE near 1 takes the feature's evidence as the WoE gives it, since each level's WoE is already the evidence it adds; a coefficient below 1 shrinks a feature's evidence where it overlaps another's, which the WoE model cannot do. In the demo project, `plan`, `tenure_months` and `channel_and_offer` have coefficients near 1, and `device_os` and `channel` near 0.3. The scorecard cannot be calibrated: its points are worked out from its coefficients, so they would stop adding up to the calibrated chance (see [`calibrate`](settings.md#calibrate)).

### LightGBM

LightGBM has three more things the settings can ask of it:

- **Gradient boosting or random forest.** `boosting_type: gbdt` among the hyperparameters, LightGBM's default, is gradient boosting, and `boosting_type: rf` is random forest. The hyperparameters a random forest needs are handed over unchanged too: LightGBM refuses `rf` unless rows or features are sampled for each tree, so give `subsample` below 1 with `subsample_freq` above 0, or `colsample_bytree` below 1, as the demo project's `random_forest.yaml` does.
- **Early stopping** (`early_stopping_rounds`). With gradient boosting, each tree is scored on the validation rows as it is added, and fitting stops once the score has not improved for that many trees in a row. The model keeps the trees up to its best score, and the log gives how many it kept, of at most `n_estimators`. The score is LightGBM's metric, log loss unless the hyperparameters name another `metric`. Early stopping does not apply to a random forest, whose trees do not build on one another, nor to any boosting type but `gbdt`: every tree is then fitted, and the log says the setting was not used.
- **Monotonic directions** (`monotonic`). A mapping of feature to direction, 1 or -1, handed to LightGBM as its `monotone_constraints`, so the predictions move only in that direction as the feature rises, other features held fixed; a test holds this. A feature in it that is not a listed feature stops the experiment with one line before any file is written. A feature that reaches LightGBM as anything but a number, such as a categorical feature, which LightGBM cannot hold to a direction, stops it with one line when the model is fitted. The log gives the directions enforced.

Only `lightgbm` uses `early_stopping_rounds` and `monotonic`. With any other algorithm, the experiment still runs, and one line of the log says which of the two was not used, so a base file that carries them still works when an ablation changes the algorithm.

## Tuning

An experiment with no `tune` section just fits, with the `hyperparameters` as given. With one, it tunes first: it searches for the hyperparameters that score best on the validation rows, and the model is one more fit with them.

- **Each trial** draws a value for each hyperparameter of `tune.ranges`, which replaces that hyperparameter's value in `hyperparameters`; a hyperparameter that is not tuned keeps its value. The trial is fitted on the training rows exactly as the model is, with the seed, the monotonic directions and early stopping on the validation rows where LightGBM has them, and scored by `tune.metric` on the validation rows. The test rows play no part, so changing only the test rows leaves the trials unchanged; a test holds this.
- **The best trial** has the highest score, or the lowest for `log_loss` and `brier_score`, which are lower is better in the dict of directions (see [Each metric's name and direction](#each-metrics-name-and-direction)), the earliest trial winning a tie. A trial is scored by `metric_value(name, target, predictions)` of `evaluation.py`, which works out the base metrics of the predictions and reads the one named. Its hyperparameters replace the tuned ones, and the model is fitted once more with them, with early stopping where LightGBM has it. That fit is the experiment's model, so it scores on the validation rows exactly what the best trial scored, and a tuned and an untuned experiment end the same way.
- **The tuner is an argument** of `run_experiment`, so it can be swapped. The default is the plain random search, `random_search(score, ranges, trials, search, seed, higher_is_better)`, which runs on a laptop and in CI. It takes a function from one trial's hyperparameters to its score on the validation rows, the ranges, the number of trials, the search, the experiment's seed and whether a higher score is better, and returns the best hyperparameters as a dict and the table of trials. Snowflake's tuner, in the Snowflake module, takes and returns the same.
- **The plain random search** draws each trial apart from the others, from `numpy.random.default_rng(seed)`: a range of two integers gives an integer, low and high included, and any other range a number drawn evenly between the two. The same settings and seed give the same trials. It has no Bayesian search: `search: bayes` stops it with one line, as only Snowflake's tuner has one.
- **Which tuner runs where:** `run_experiment` and `run_batch`, called in a notebook, a test or anywhere outside a job, tune with the plain random search. The [job entry](jobs.md) passes Snowflake's tuner, `snowflake.tuner`, so an experiment run as a Snowflake job is tuned by Snowflake.
- **Snowflake's tuner** runs Snowflake's hyperparameter tuner inside the job. With `search: random`, Snowflake's random search, seeded with the experiment's seed, draws a range of two integers as an integer, low and high included, and any other range evenly, as the plain random search does, though not the same draws. With `search: bayes`, Snowflake's Bayesian search, which takes only even ranges and no seed, draws every range as a number, and a hyperparameter whose range is two integers is rounded to the nearest integer inside the trial, before the fit. Its table of trials has the plain random search's columns, with the rounded values, and the best trial is picked by the same rule; the model is then fitted once more by the pipeline, as after the plain random search. Its plain parts (the search space, the rounding, the table of trials) are tested in CI; the tuner itself runs only in a job.
- **The WoE model and the IV model have nothing to tune:** a `tune` section with either stops the experiment with one line before any file is written.

The record holds the table of trials as `trials.csv`, and the log the number of trials, the best score and the best hyperparameters. The demo project's `tuned.yaml` is an ablation of its base file that adds a `tune` section: 20 trials of `num_leaves` and `learning_rate` by Snowflake's Bayesian search (`search: bayes`), so it runs only as a Snowflake job; outside one, the plain random search stops it with one line. To run it in a notebook, give `search: random`.

## Calibration

An experiment with `calibrate: true` calibrates its model: one decision per experiment, with `calibration_method` (`sigmoid` unless the settings say) saying how. After the model is fitted, with tuning and early stopping exactly as without calibration, it is wrapped in scikit-learn's `CalibratedClassifierCV` around the fitted model frozen by `FrozenEstimator`, so it is not fitted again, and that calibrated model is fitted on the validation rows, and on nothing else. **The calibrated model is the model:** it is saved as `model.pkl`, and its `predict_proba` on treated rows gives calibrated chances in one call, the way a model is calibrated in a notebook. Changing only the test rows leaves the calibrated model's predictions on the validation rows unchanged; a test holds this. `calibrate_model(model, x, y, method)` makes the calibrated model from a fitted model and the validation rows' treated features and target. Only `lightgbm` and `logistic` can be calibrated: `calibrate: true` with `woe`, `iv` or `scorecard` is refused by the settings check (see [`calibrate`](settings.md#calibrate)).

The two methods are scikit-learn's own:

- **`sigmoid`** is Platt scaling: a logistic curve fitted on the model's `decision_function` where it has one (logistic regression: its log odds), and on its predicted chances otherwise (LightGBM). For a model that ranks better than chance it keeps the order of the predictions, so the AUC, the Gini, the KS and the average precision stay as they were, and only the chances move. scikit-learn smooths the 0/1 targets a little towards each other before fitting, so the mean calibrated prediction of the validation rows is close to their target rate, not on it (0.0003 above it on the tests' 97 validation rows).
- **`isotonic`** fits a step line of the target rates that never falls as the model's score rises: where the target rate would fall, the rows are pooled into their mean. The mean calibrated prediction of the validation rows is their target rate exactly. It bends more freely than the sigmoid, so it needs more validation rows, and many rows share a step, so predictions become ties, which can change the ranking metrics a little.

A test holds each method's mean on the validation rows, for `lightgbm` and `logistic`. The calibration lives inside `model.pkl`, not in a readable file of its own: this is the one exception to [ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)'s readable files, recorded there.

**The base model** is the fitted model inside the calibrated model, as it was before its calibration. What reads the model itself rather than scoring rows reads the base model: LightGBM's built-in importance and its SHAP values, and the logistic regression's coefficients, so they are written for a calibrated experiment exactly as for the same experiment with `calibrate: false`; a test holds this. In a notebook, `base_model(model)` returns the base model of a calibrated `model.pkl`. Everything that scores rows uses the calibrated model: every metric, table and plot, the importance table among them, is of the calibrated model, and each is given once.

**To see what calibration changed, run the same experiment with `calibrate: false` and compare the two**, as the demo project's `base` and `calibrated` experiments are. Calibration comes after the fit, so both fit the same model, trial for trial: the base model of the calibrated experiment scores every row exactly as the other experiment's model, and a test holds this. Their metrics tables, their calibration plots, and their rows of the [comparison table](comparison.md) then show what calibration moved.

**The validation rows are used for tuning, early stopping and calibration, so only the test rows judge a model** ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)). Every trial is scored on them, early stopping picks the number of trees on them, and the calibration is fitted on them, so the metrics of the validation rows lean towards the model, and those of a calibrated model most: its `mean_prediction` there is the `baseline` exactly with isotonic. Read the test rows' metrics to judge it; the log, a batch's closing table and the comparison table give the test rows first (see [Reading the results on the test rows](#reading-the-results-on-the-test-rows)). The trials of tuning are scored before calibration, on the model as it is fitted, since calibration comes after the fit. The main metric in the log, in an [experiment batch](batch.md)'s closing table and in the [comparison table](comparison.md)'s order is the model's, the calibrated model's when calibration is on.

## Metrics

The metrics table is one long table with a row per row set, segment, level and metric (`metrics_table`), so every number can be found, filtered and checked, and any two experiments compared:

| Column | What it holds |
| --- | --- |
| `row_set` | `test`, `training` or `validation`, in that order: the test rows, which judge a model, first |
| `segment`, `level` | the segment's column and level, as text; both `(all rows)` for all the rows of a row set. The `(all rows)` rows of every row set come first, then the segments' rows: by row set, then segment in the order of the `segments` setting, then level in level order |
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
| `accuracy_always_no` | The accuracy of always predicting the other class: `1 - baseline`, the share of the rows of the other class. Read every `accuracy_at_<t>` beside it. |
| `ece` | The expected calibration error: the average, weighted by rows, of the gap between each decile's mean prediction and its target rate, the gap taken without its sign. 0 is a model whose chances are the target rates seen in every decile. Lower is better. It can be worked out by hand from the [calibration table](#evaluation-tables-and-plots): `sum(n * abs(mean_prediction - target_rate)) / sum(n)` over a row set's deciles. It uses the deciles of the model's own predictions, as the calibration table does: for a calibrated experiment, the calibrated model's. |
| `target_rate_rises` | How many deciles have a higher target rate than the decile before them, deciles with no rows skipped. 0 means the target rate never rises down the deciles, as for a model that puts the rows in a good order; each rise is a place where a lower decile holds more of the positive class than the one above it. Lower is better. It uses the deciles of the model's own predictions, for a calibrated experiment the calibrated model's; isotonic calibration ties many rows, and a tied group goes whole into one decile, so it can differ from the `calibrate: false` twin's. |
| `precision_at_<t>` | For each threshold `t` the `thresholds` setting names: of the rows predicted at or above `t`, the share of the positive class. Missing when no row is at or above `t`. It, and the three below, are worked out by scikit-learn's `precision_score`, `recall_score`, `f1_score` and `accuracy_score`. |
| `recall_at_<t>` | Of the positive class's rows, the share predicted at or above `t`. |
| `f1_at_<t>` | The F1 of the positive class at `t`: `2 * TP / (2 * TP + FP + FN)`, where TP are the positive-class rows at or above `t`, FP the other-class rows at or above it and FN the positive-class rows below it. It is the harmonic mean of precision and recall, and 0, not missing, when no row is at or above `t`. |
| `accuracy_at_<t>` | The share of all the rows whose class `t` gets right: positive-class rows at or above it and other-class rows below it. |
| `lift_top_<s>` | For each top share `s` the `top_shares` setting names, `[0.01, 0.05, 0.1, 0.25]` when not given: the lift of the top share, as in `top_shares.csv`, such as `lift_top_0.1`. Missing when the top share holds more than the `ceil(s * n)` rows it asks for, so a number named for the top 10% never covers more than that (see [Top shares and the confusion matrix](#top-shares-and-the-confusion-matrix)). Isotonic calibration gives many rows the same prediction: a tie then often widens the top share, so `lift_top_<s>` and `capture_rate_top_<s>` are often missing for an isotonic experiment where its `calibrate: false` twin gives them. |
| `capture_rate_top_<s>` | The capture rate of the top share, as in `top_shares.csv`, such as `capture_rate_top_0.1`, missing when its lift is. |

AUC, Gini, KS and average precision say how well the model ranks the rows; log loss, the Brier score, the ECE and the mean prediction against the baseline say how near its chances are to the target rates. The gap between the training rows and the held-out rows shows overfitting.

**Precision, recall and F1 are of the positive class only**, the rows worth finding, such as the leads that convert: the many rows of the other class never flatter them. **Read accuracy beside `accuracy_always_no`.** When the positive class is rare, a model that predicts the other class for every row is right for most rows, so an accuracy near `accuracy_always_no` says nothing about the model, however high it is.

Each column the `segments` setting names repeats every metric for each of its levels, in each row set, so the table shows where the model is weak. The column need not be a feature. Its levels follow the level rules, as the EDA tables form them: its 10 most frequent values then `(other)`, or a numeric column's at most 10 equal-frequency buckets (each of its values, when it has 10 or fewer), then `(missing)`. They are learned once from all the experiment's rows and given to each row set, so a level means the same in every row set, and every row set lists every level, with its rows or none.

A level with fewer rows than `min_segment_rows` (30 unless the settings say), or rows that do not hold both classes, gets every metric missing and raises nothing; its row counts are still shown. All the rows of a row set have no minimum, but rows of a single class get missing metrics there too. The same data and the same settings give the same metrics.

### Key metrics

The metrics table is long, so the record also holds the **key metrics**, the few metrics read first, as `metrics_key.csv` (`key_metrics_table(metrics, top_shares)`): one row per metric and the columns `metric`, `test`, `training` and `validation`, each the value on all the rows of that row set. The rows are `auc`, then `lift_top_<s>` and `capture_rate_top_<s>` for each top share in the order the `top_shares` setting names them, then `baseline` and `target_rate_rises`: the ranking, the leads worked at each top share, and the calibration check. With `top_shares: []` there is no top share row. Each value is read from the all-rows row of the metrics table, never worked out again, so the two files always agree; a value missing there, such as the lift of a widened top share, is written as missing, so the file has the same rows for the same settings.

### Each metric's name and direction

Each metric's name and direction are written once, in three dicts at the top of `evaluation.py`, which hold only text:

- `METRIC_DIRECTIONS`: each base metric, in the table's order, from `auc` to `target_rate_rises`;
- `THRESHOLD_METRIC_DIRECTIONS`: `precision`, `recall`, `f1` and `accuracy`, given at each threshold;
- `TOP_SHARE_METRIC_DIRECTIONS`: `lift` and `capture_rate`, given at each top share.

A direction is `"higher"` when a higher value is better, `"lower"` when a lower one is, or none (`None`) for a number that only describes the rows. The baseline, the mean prediction and `accuracy_always_no` have no direction; `log_loss`, `brier_score`, `ece` and `target_rate_rises` are lower is better; every other metric, every metric at a threshold or a top share among them, is higher is better. `metric_direction(name)` gives the direction of any name of the table, such as `lift_top_0.1`, from these dicts. A [main metric](settings.md#main_metric) must have a direction, and the [comparison table](comparison.md) sorts by the main metric's direction; tuning picks its best trial by the direction of its metric, read from the same dict.

The two name patterns are each written once too: `threshold_metric_name(metric, threshold)` gives `<metric>_at_<threshold>`, such as `precision_at_0.5`, and `top_share_metric_name(metric, share)` gives `<metric>_top_<share>`, such as `lift_top_0.1`, the number written as Python writes it. `metric_names(thresholds, top_shares)` gives every name of the table from the dicts and these two functions, and the table fills exactly those names, in that order; a test holds this. Adding a base metric is one entry in `METRIC_DIRECTIONS` and one plain line in the working out of the metrics. Adding a metric at each threshold or at each top share is one entry in its dict and two plain lines in the working out's loop over the thresholds or the top shares: one builds its name with the same two functions, and one works it out.

The name a metric of a row set is logged under, to the run and as a column of the comparison table, is built once too: `logged_metric_name(metric, row_set)` in `record.py` gives `<metric>_<row_set>`, such as `auc_validation`; a calibrated experiment's metrics, the calibrated model's, are logged under the same names. A test holds that the comparison table's metric columns are the names the record logs.

## Evaluation tables and plots

Beside the metrics table, every experiment writes the same tables and plots, for every algorithm, with no setting to pick among them. A LightGBM experiment writes its built-in importance too (see [LightGBM's built-in importance](#lightgbms-built-in-importance)).

**Start reading a record with the lift table and the cumulative gains**, `lift_by_decile.csv` and `cumulative_gains.png`, on the test rows. Together they answer the question that decides between two models that put rows in order, such as leads to work: how much better than the baseline are the rows at the top of the order, how sure is that, and what share of all the positive class do they hold? The metrics table and the other plots then say the rest.

**Deciles.** The lift and calibration tables, and the `ece` and `target_rate_rises` metrics, put each row set's rows in deciles of the prediction: decile 1 holds its highest tenth of predictions and decile 10 its lowest. The rows are put in order of the prediction, the highest first, and rows with the same prediction, a tied group, all take the place of the group's last row; with that place p, of n rows, the decile is `(p - 1) * 10 // n + 1`. So rows with the same prediction are always in the same decile, and the order of the rows in the table changes nothing, which matters because a Snowflake table has no row order; a test holds this. With no tied predictions the deciles differ in size by at most one row. A tied group that would cross a decile's edge goes whole into the later decile, so a decile can hold more or less than a tenth of the rows, as its `share` in the lift table shows, and a decile can be left with no rows: a model whose highest prediction is shared by more than a tenth of the rows, such as the WoE model on few features, has no decile 1. A row set of fewer than 10 rows leaves some deciles with none too. A decile with no rows has no row in the tables. `deciles(predictions)` in `evaluation.py` is the one place the rule is worked out.

| Table | Function | What it shows |
| --- | --- | --- |
| `lift_by_decile.csv` | `lift_table(row_sets, target, predictions)` | For each row set and decile: its rows, positive-class rows, target rate, the row set's baseline and the lift, the lift interval, and the same counted from decile 1 down to it, with the capture rate (see [The lift table](#the-lift-table)). |
| `top_shares.csv` | `top_shares_table(row_sets, target, predictions, top_shares)` | For each row set and top share: the share asked for, its rows and the share of the rows it actually holds, its positive-class rows, target rate, the row set's baseline, lift and lift interval, capture rate and mean prediction (see [Top shares and the confusion matrix](#top-shares-and-the-confusion-matrix)). |
| `confusion_matrix.csv` | `confusion_matrix_table(row_sets, target, predictions, thresholds, top_shares)` | For each row set, at each threshold and each top share: the true positives, false positives, false negatives and true negatives, and the share of the row set's rows in each (see [Top shares and the confusion matrix](#top-shares-and-the-confusion-matrix)). |
| `calibration_by_decile.csv` | `calibration_table(row_sets, target, predictions)` | For each row set and decile: its rows (`n`), its `mean_prediction` beside its `target_rate`. Where the two are near, the model's chances are the target rates seen; a target rate above the mean prediction means the chances are too low there. The deciles are those of the model's predictions, the calibrated model's when calibration is on. |
| `importance.csv` | `importance_table(score_rows, features, target, seed)` | For each feature, how far the AUC on the test rows falls when its values are shuffled (`auc_drop`), and the spread of that fall (`auc_drop_std`), the largest fall first. |

**Importance** is as the glossary defines it: the fall in a model's score, the AUC on the test rows, when one feature's values are shuffled. Each feature in turn is shuffled among the test rows 5 times, the other features left as they were, and each fall is the AUC of the test rows as they are less the AUC with the feature shuffled; `auc_drop` is the mean of the 5 falls and `auc_drop_std` their standard deviation. The shuffles are drawn from `numpy.random.default_rng(seed)` with the experiment's seed, so the same data, settings and seed give the same importance table; a test holds this. A feature is shuffled as the table holds it, before the treatment steps, and the shuffled rows are treated and scored as every row is, so a feature counts once however many columns its treatment makes, and importance means the same for every algorithm, the WoE model and the IV model included. A fall near 0 is a feature the model makes no use of on the test rows, and a fall below 0 means shuffling happened to help. Correlated features share their importance: shuffling one leaves the other to carry what they both tell, so each can look less important than the pair is.

The plots, as `.png`:

| Plot | What it shows |
| --- | --- |
| `roc.png` | The ROC curve of each row set, the true positive rate against the false positive rate as the cut-off falls, with each row set's AUC in the legend and a dashed line for a model no better than chance. |
| `precision_recall.png` | The precision-recall curve of each row set, with each row set's baseline, the precision of a model no better than chance, as a dotted line of the curve's colour and in the legend. |
| `calibration_by_decile.png` | Each row set's deciles from the calibration table, the target rate against the mean prediction, with a dashed line where the two are equal: perfect calibration. One line per row set, of the model's predictions, the calibrated model's when calibration is on; to see how far calibration moved each decile towards the dashed line, set the plot beside that of the `calibrate: false` twin. |
| `class_predictions.png` | A panel per row set, each with a histogram of the predictions of each class: the share of the class's rows in each of 20 equal ranges from 0 to 1. The less the two overlap, the better the model separates the classes. |
| `lift_by_decile.png` | Each row set's lift by decile from the lift table, with a dashed line at a lift of 1. |
| `cumulative_gains.png` | The cumulative gains: each row set's capture rate against the cumulative share of its rows, from the lift table. Each curve starts at 0 and 0 and has a point at the end of each decile, at the actual cumulative share of the rows, so it stays right when ties make the deciles uneven. A dashed line marks a model no better than chance, which reaches 10% of the positive class in the first 10% of the rows; the further a curve is above it, the more of the positive class the top of the order holds. A row set with no positive-class rows has no curve. |
| `importance.png` | A bar per feature of its mean fall in AUC on the test rows, the largest at the top, each with a line one standard deviation either side. |

Every table and plot is of the model's predictions, the calibrated model's when calibration is on, and the importance table shuffles the features of that model too. Only LightGBM's built-in importance reads the base model, as it reads the trees themselves (see [Calibration](#calibration)).

The ROC and precision-recall plots leave out a row set that does not hold both classes, and the predictions plot a class with no rows in a row set; the checks before fitting make sure an experiment's row sets hold both. The plots are drawn on matplotlib figures made directly, never through pyplot, so no figure is opened or displayed, and a notebook, a test and a job with no screen write them the same way; a test holds that running an experiment leaves no figure open.

### The lift table

`lift_by_decile.csv` has a row per row set and decile that has rows, the row sets in the order test, training, validation and the deciles from 1. A lift is a target rate over the row set's baseline, the target rate of all its rows.

| Column | What it holds |
| --- | --- |
| `row_set`, `decile` | the row set, and the decile: 1 for the highest predictions |
| `n` | the decile's rows |
| `share` | `n` over the row set's rows: a tenth, unless ties moved rows into or out of the decile |
| `n_positive` | the decile's positive-class rows |
| `target_rate` | `n_positive / n` |
| `baseline` | the row set's baseline, its positive-class rows over its rows, the same on every row of the row set: what each lift is divided by. 0 for a row set with no positive-class rows |
| `lift` | the target rate over the baseline. A lift of 2 in decile 1 means the highest tenth of predictions holds twice the row set's share of the positive class; a model that ranks well has lifts that fall from decile 1 to decile 10 |
| `lift_low`, `lift_high` | the lift interval: the low and high ends of the 95% Wilson interval of the decile's target rate, each divided by the baseline (see [The Wilson interval behind the lift interval](#the-wilson-interval-behind-the-lift-interval)) |
| `cumulative_n`, `cumulative_share` | the rows from decile 1 down to this decile, and their share of the row set's rows |
| `cumulative_n_positive` | the positive-class rows from decile 1 down to this decile |
| `cumulative_target_rate` | `cumulative_n_positive / cumulative_n` |
| `cumulative_lift` | the cumulative target rate over the baseline: the lift of working every row from decile 1 down to this one |
| `capture_rate` | `cumulative_n_positive` over the row set's positive-class rows: the share of all the positive class reached by working the rows from decile 1 down to this one |

The last decile of a row set reaches all of it: its `cumulative_n` and `cumulative_n_positive` are all the row set's rows and positive-class rows, its capture rate is 1 and its cumulative lift is 1. A row set with no positive-class rows has a baseline of 0 and every lift, its interval, the cumulative lift and the capture rate missing, and raises nothing.

**In sales terms**, for a model that scores leads, where a lead that converts is a positive-class row, the columns read:

| Sales term | Column |
| --- | --- |
| Leads | `n` |
| Opps | `n_positive` |
| Conv. rate | `target_rate` |
| Lift | `lift` |
| Cumulative capture | `capture_rate` |
| Cumulative lift | `cumulative_lift` |

The columns keep general names, because the toolkit is not only for leads.

**The lift interval** is the range a decile's lift plausibly lies in, given how few or many rows it has: the fewer the rows, the wider it is; it is missing when the lift is, and [The Wilson interval behind the lift interval](#the-wilson-interval-behind-the-lift-interval) gives its formula and a worked example.

### The Wilson interval behind the lift interval

**The question it answers.** A decile's rows are a sample: the leads of another month, scored by the same model, would give a somewhat different target rate in decile 1, and so a different lift. The lift interval answers "how far from the lift seen could this model's lift in this decile plausibly be?" A small group's lift is less sure than a large one's: 3 positive-class rows of 10 and 30 of 100 are both a target rate of 0.3, but one positive-class row more or fewer moves the first by 0.1 and the second by 0.01. So the fewer the rows, the wider the interval.

**The formula.** For a group of rows, such as a decile:

- `n` is the group's rows, and `k` its positive-class rows;
- `k / n` is its target rate;
- `z` is 1.96, the number of standard errors either side that gives a 95% interval;
- `b` is the row set's baseline, the target rate of all its rows.

The ends of the 95% Wilson interval of the target rate are

`(k + z**2 / 2 - z * sqrt(k * (n - k) / n + z**2 / 4)) / (n + z**2)` and `(k + z**2 / 2 + z * sqrt(k * (n - k) / n + z**2 / 4)) / (n + z**2)`

and the lift interval is each end divided by `b`. The middle of the interval, `(k + z**2 / 2) / (n + z**2)`, is the target rate pulled a little towards 0.5, the more so the fewer the rows.

**Why not the target rate plus or minus a margin.** The simple interval, `k / n` plus or minus `z * sqrt((k / n) * (1 - k / n) / n)`, fails for small groups and for target rates near 0 or 1:

- With no positive-class rows, or all of them, its margin is 0: 0 of 10 rows gives an interval of 0 to 0, as if 10 rows made the target rate certain. The Wilson interval of 0 of 10 is 0 to 0.2775.
- Near 0 its low end falls below 0, a target rate that cannot be: 1 of 10 gives -0.0859 to 0.2859. The Wilson interval of 1 of 10 is 0.0179 to 0.4042.
- For a small group, it holds the true target rate less often than the 95 times in 100 it claims.

The Wilson interval always stays between 0 and 1 and holds the true target rate about as often as it claims, even for small groups. For a large group with a target rate away from 0 and 1, the two give nearly the same ends.

**A worked example.** A row set of 100 rows holds 10 positive-class rows. Its decile 1, the 10 rows with the highest predictions, holds 3 of them. Each number below is worked out from the ones above it; a test hands these rows to the lift table and holds its target rate, lift, the ends of the Wilson interval and the lift interval to the numbers in the last column.

| Symbol | What it is | Worked out | Value |
| --- | --- | --- | --- |
| `N` | the row set's rows | given | 100 |
| `K` | the row set's positive-class rows | given | 10 |
| `b` | the baseline | `K / N` = 10 / 100 | 0.1 |
| `n` | decile 1's rows | given | 10 |
| `k` | decile 1's positive-class rows | given | 3 |
| `p` | decile 1's target rate | `k / n` = 3 / 10 | 0.3 |
| `lift` | decile 1's lift | `p / b` = 0.3 / 0.1 | 3 |
| `z**2` | z squared | 1.96 * 1.96 | 3.8416 |
| `middle` | the top of the middle | `k + z**2 / 2` = 3 + 1.9208 | 4.9208 |
| `margin` | the top of the margin | `z * sqrt(k * (n - k) / n + z**2 / 4)` = 1.96 * sqrt(2.1 + 0.9604) = 1.96 * 1.74940 | 3.42882 |
| `bottom` | the bottom of both ends | `n + z**2` = 10 + 3.8416 | 13.8416 |
| `low` | the low end of the Wilson interval | `(middle - margin) / bottom` = 1.49198 / 13.8416 | 0.10779 |
| `high` | the high end of the Wilson interval | `(middle + margin) / bottom` = 8.34962 / 13.8416 | 0.60323 |
| `lift_low` | the low end of the lift interval | `low / b` = 0.10779 / 0.1 | 1.0779 |
| `lift_high` | the high end of the lift interval | `high / b` = 0.60323 / 0.1 | 6.0323 |

So decile 1's lift is 3, with a lift interval of 1.08 to 6.03: with only 10 rows, the model's lift in decile 1 could plausibly be anywhere from about 1, no better than chance, to about 6. The interval is not even about the lift, 1.92 below it and 3.03 above, because a target rate cannot fall below 0 and the Wilson interval is pulled towards 0.5.

**How to read it.**

- **The baseline is taken as known.** Only the group's rows are treated as a sample; both ends are divided by the row set's baseline as if it were exact. Its own noise is left out, so the interval is a little narrower than it would be with it, most for a small row set.
- **The interval is of one model at a time.** It says how sure one model's lift in one group is, not whether one model's lift is higher than another's.
- **Overlapping intervals do not show two models to be equal.** Two intervals can overlap while one model is truly better: the gap between two lifts is surer than each lift alone suggests, and two models scored on the same rows share those rows, so their lifts are not independent. Telling whether one model's lift beats another's on the same rows needs a test of the gap, which the pipeline does not give.
- **95% is of the method, not of one interval.** Worked out this way on many samples, about 95 intervals in 100 hold the true target rate; any one interval either holds it or not.

On the demo project, the base experiment's lift in the top 10% of its 966 validation rows is 2.29, with a lift interval of 1.84 to 2.74; drawing the rows again with replacement 1,000 times (a bootstrap) gives 1.87 to 2.79, so the formula and the draws nearly agree at that size.

**Read more:** [the Wilson score interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval), in Wikipedia's "Binomial proportion confidence interval" article, with the other intervals it is compared with.

### Top shares and the confusion matrix

A top share is the rows with the highest predictions, down to a share of a row set's rows: the leads a team would work. The `top_shares` setting names the shares, the top 1%, 5%, 10% and 25% when not given, so the model can be read at the size a sales team works: how good the top leads are, and what is caught and missed.

**Which rows a top share holds.** Of a row set's n rows, a top share asks for `ceil(share * n)` rows, or 10 if that is more (or n, when n is below 10), so a top 1% is never a handful of rows. It treats ties as the deciles do: it takes whole tied groups of predictions from the top while they fit, so a tied group that would cross its edge is left out whole and the top share holds fewer rows than it asks for. When that gives fewer than 10 rows (or n), it takes in whole tied groups until it has them, so the top share holds more. The product is rounded before `ceil`, so a floating-point error, such as `0.07 * 200 = 14.000000000000002`, never adds a row. With no ties and at least 10 rows to ask for, the top 10% and decile 1 hold the same rows, with the same lift and lift interval; a test holds this.

`top_shares.csv` has a row per row set and top share, the row sets in the order test, training, validation and the top shares in the order the setting names them. It is of the model's predictions, the calibrated model's when calibration is on.

| Column | What it holds |
| --- | --- |
| `row_set` | the row set |
| `top_share` | the share asked for, such as `0.1` |
| `n` | the rows the top share holds |
| `share` | `n` over the row set's rows: the share it actually holds, as `share` is in the lift table. It differs from `top_share` when the 10-row minimum raised it or a tie narrowed or widened it |
| `n_positive` | its positive-class rows |
| `target_rate` | `n_positive / n`: what is elsewhere called **precision @k** |
| `baseline` | the row set's baseline, as in the lift table: the same on every row of the row set, and 0 for a row set with no positive-class rows, whose lifts, lift interval and capture rate are missing |
| `lift` | the target rate over the baseline |
| `lift_low`, `lift_high` | the lift interval, worked out as in the lift table (see [The Wilson interval behind the lift interval](#the-wilson-interval-behind-the-lift-interval)) |
| `capture_rate` | `n_positive` over the row set's positive-class rows: what is elsewhere called **recall @k** |
| `mean_prediction` | the mean prediction of its rows. Set beside the target rate, it says whether the chances given to the best leads can be believed |

The metrics table repeats the lift and the capture rate of each top share as `lift_top_<share>` and `capture_rate_top_<share>`, for every row set and every level of a segment, so they are logged to a run like any other metric (see [Metrics](#metrics)). There they are missing when the top share holds more rows than the `ceil(share * n)` it asks for, raised to 10 rows or widened by a tie, so a number named for the top 10% never covers more than that; `top_shares.csv` still gives the row, with the share it actually holds. Isotonic calibration gives many rows the same prediction, so for an isotonic experiment a tie often widens the top share and leaves both metrics missing. Accuracy, F1, log loss and AUC are not worked out for a top share: at a fixed share of the same rows, accuracy and F1 put models in the same order as the lift does, and log loss can reward the worse model.

`confusion_matrix.csv` has a row per row set and each threshold or top share, the row sets in the order test, training, validation, then within each every threshold of the `thresholds` setting and then every top share, in the order given. A threshold or a top share picks the rows predicted positive, the leads worked: at a threshold, the rows predicted at or above it, as for `precision_at_<t>` and `recall_at_<t>`; at a top share, the rows of the top shares table. It is of the model's predictions, the calibrated model's when calibration is on, and has no plot.

| Column | What it holds | In terms of leads |
| --- | --- | --- |
| `row_set` | the row set | |
| `cut` | whether the row is of a threshold or a top share: `threshold` or `top share` | |
| `cut_value` | the threshold, or the top share asked for | |
| `n` | the row set's rows, which the four counts add up to | all the leads |
| `true_positives` | positive-class rows predicted positive | converters worked |
| `false_positives` | other rows predicted positive | non-converters worked |
| `false_negatives` | positive-class rows not predicted positive | converters missed |
| `true_negatives` | other rows not predicted positive | non-converters left alone |
| `true_positives_share`, `false_positives_share`, `false_negatives_share`, `true_negatives_share` | each of the four counts over `n`: the share of the row set's rows in that cell, so the four add up to 1. A true positives share is over all the rows, so it is not the true positive rate (recall) | the share of all the leads in each cell |

So "if we work the top 10%, how many converters do we miss?" is `false_negatives` in the row whose `cut` is `top share` and whose `cut_value` is 0.1. At a threshold, `true_positives / (true_positives + false_positives)` is `precision_at_<t>` and `true_positives / (true_positives + false_negatives)` is `recall_at_<t>`; a test holds this.

A top shares table or confusion matrix that fails, or a top share's metric, follows the rule of the other outputs: it is left out and logged (see [What stops an experiment and what does not](#what-stops-an-experiment-and-what-does-not)).

### LightGBM's built-in importance

A LightGBM experiment writes two more files: its built-in importance, what the model itself says about its features, beside the importance from shuffling. An experiment of any other algorithm writes neither, as what its model says about its features is in the record already: the coefficients of logistic regression and the scorecard, the scorecard's points, and the information values of the WoE and IV models in `model.json`.

| File | Function | What it shows |
| --- | --- | --- |
| `lightgbm_importance.csv` | `lightgbm_importance_table(model, x, seed)` | A row per column the model was given, the largest gain first: its `gain`, the total gain of the splits on it; its `splits`, how many splits use it; and its `mean_abs_shap`, the mean absolute SHAP value of the test rows. |
| `lightgbm_importance.png` | | Two panels, each with a bar per feature, in the table's order, the largest gain at the top: the gain on the left, the mean absolute SHAP value on the right, so the two views can be compared feature by feature. |

- **The SHAP values** are LightGBM's own feature contributions (`pred_contrib`), so no package is added. `lightgbm_shap_values(model, x)`, a function of the module `lightgbm_model.py` that the package does not export, gives them for each row: a column per feature, then `expected_value`, on the log odds of the positive class, so a row's contributions and the expected value add up to the log odds of its prediction; a test holds this for gradient boosting and for a random forest. A random forest's prediction is the mean of its trees, while LightGBM adds up the trees' contributions, so for a random forest they are divided by the number of trees, which puts them on the same scale as gradient boosting's.
- **The rows** are the test rows, treated as the model's rows are, or 10,000 of them drawn with the experiment's seed when there are more: SHAP values take time, and on one thread 99,560 rows took 35 seconds for the demo project's base model and 259 seconds for its random forest. The same data, settings and seed give the same table, with more than 10,000 test rows too; a test holds this.
- **With early stopping**, the gain, the split counts and the SHAP values are of the trees the model kept; a test holds this.

**How to read it.** The gain and the split counts come from fitting on the training rows, not from held-out rows, and they favour features with many distinct values, which offer more places to split: a feature can gain much from fitting noise. The mean absolute SHAP value says how much a feature moves the predictions, and not in which direction. The importance from shuffling, `importance.csv`, is the one to trust: it is worked out on the test rows, and says how far the model's score falls without the feature. The built-in importance shows what the model used in fitting; a feature high there and low in `importance.csv` was used more than it helps.

A table or plot of the built-in importance that fails follows the rule of the other outputs: it is left out and logged, and the plot is not drawn when the table failed (see [What stops an experiment and what does not](#what-stops-an-experiment-and-what-does-not)).

## Reading the results on the test rows

The test rows judge a model, so wherever the results are read, the test rows come first, with the validation rows beside them so that overfitting shows. The validation rows chose the trials, the trees and the calibration, so a model fits them a little better than new rows; a value on the validation rows well above the one on the test rows says it fits them much better, which is overfitting.

- **The log ends with the lift table of the test rows**, then one line with the main metric on the test rows and on the validation rows. The lift table gives each decile's rows, positive-class rows, target rate and lift, its lift interval, then the cumulative share of the rows, the capture rate and the cumulative lift, every rate, lift and share to three decimals: the values of `lift_by_decile.csv` (see [The lift table](#the-lift-table), whose sales terms read the same columns). With `calibrate` on, both are of the calibrated model, the model, and read the same as without it. When an output of the evaluation failed, its lines and their count still come after them, the count last.
- **A batch's closing table** has `test_value`, then `validation_value`, in a notebook and in a job (see [The closing table](batch.md#the-closing-table)).
- **The comparison table** is ordered by the main metric on the test rows, and after `status` come the main metric, the lift at the top 10% and the capture rate at the top 10%, each on the test and then the validation rows (see [The comparison table](comparison.md#how-to-read-it)).

For the demo project's base experiment, the log ends:

```text
The lift table of the test rows:
 decile   n  n_positive  target_rate  lift  lift_low  lift_high  cumulative_share  capture_rate  cumulative_lift
      1 104          65        0.625 2.498     2.114      2.845             0.100         0.250            2.498
      2 104          48        0.462 1.844     1.474      2.226             0.200         0.435            2.171
      3 104          54        0.519 2.075     1.695      2.449             0.300         0.642            2.139
      4 104          29        0.279 1.114     0.806      1.485             0.400         0.754            1.883
      5 104          27        0.260 1.037     0.739      1.404             0.500         0.858            1.714
      6 104          10        0.096 0.384     0.212      0.671             0.601         0.896            1.492
      7 104           9        0.087 0.346     0.185      0.625             0.701         0.931            1.328
      8 104           7        0.067 0.269     0.132      0.529             0.801         0.958            1.196
      9 104           6        0.058 0.231     0.107      0.480             0.901         0.981            1.089
     10 103           5        0.049 0.194     0.084      0.434             1.000         1.000            1.000
auc on the test rows: 0.7970, on the validation rows: 0.7902 (the main metric).
```

Working the top 10% of these test rows reaches 25% of the positive class, at 2.5 times the baseline's target rate; the top 30% reaches 64%.

Every one of these is of the model's predictions, the calibrated model's when calibration is on. Tuning, early stopping and calibration stay on the validation rows, so the test rows are still never used to choose anything inside an experiment: changing only the test rows leaves the trials and the calibration unchanged, and tests hold both.

### Choosing between experiments

Inside an experiment the test rows choose nothing, but the owner who keeps the best of many experiments by their scores on the same test rows uses those rows to choose. Each score holds some luck of the rows drawn, and the best of many scores is more likely than the others to hold good luck, so **the winner looks a little too good**: its test value is a little higher than it would score on new rows. The more experiments compared, and the nearer their scores, as when their lift intervals overlap, the more of the winner's lead may be luck. The order is still worth reading; it is the winning number that leans high.

To check a candidate on fresh rows, a [split by dates](#the-split-by-dates) can name a later test range: run the candidate again with only `split.test` changed to a range after every row the experiments were compared on (see [`split.test`](settings.md#splittest)). Its training and validation rows are as they were, so the model is fitted as before, and the later range's rows are ones no choice was made on. Scoring a saved model on a new table, with the full evaluation, is on the backlog.

## The record

The record is one folder holding everything the experiment writes about itself:

| File | What it holds |
| --- | --- |
| `settings.yaml` | the resolved settings, the `hypothesis` among them, with no `base` left in them, so the record stays exact after the base file is edited, and with the default of each setting the file leaves out that has one, so it is longer than the settings file (see [Resolving, checking and filling](settings.md#resolving-checking-and-filling)) |
| `metrics.csv` | the metrics table; a level whose text pandas reads as missing, such as an empty text, reads back as it was written with `pd.read_csv(path, keep_default_na=False, na_values={"value": [""]})` |
| `metrics_key.csv` | the key metrics: one row per key metric and one column per row set, the values of the all-rows rows of `metrics.csv` (see [Key metrics](#key-metrics)) |
| `lift_by_decile.csv`, `calibration_by_decile.csv`, `importance.csv` | the lift and calibration tables by decile of each row set, and the importance table on the test rows (see [Evaluation tables and plots](#evaluation-tables-and-plots)) |
| `top_shares.csv`, `confusion_matrix.csv` | the top shares table and the confusion matrix of each row set (see [Top shares and the confusion matrix](#top-shares-and-the-confusion-matrix)) |
| `roc.png`, `precision_recall.png`, `calibration_by_decile.png`, `class_predictions.png`, `lift_by_decile.png`, `cumulative_gains.png`, `importance.png` | the plots (see [Evaluation tables and plots](#evaluation-tables-and-plots)) |
| `lightgbm_importance.csv`, `lightgbm_importance.png` | LightGBM only: its built-in importance, the gain, split counts and mean absolute SHAP value of each column the model was given, and their plot (see [LightGBM's built-in importance](#lightgbms-built-in-importance)) |
| `model.pkl` | the fitted LightGBM model, logistic regression or the scorecard's logistic regression, as one file written with Python's pickle; with `calibrate` on, the calibrated model, scikit-learn's `CalibratedClassifierCV` around the frozen base model (see [Calibration](#calibration)) |
| `model.json` | in place of `model.pkl`, the WoE model or the IV model as its readable tables: `baseline`, its `log_odds`, and for each feature its `weight` (1 in the WoE model, its share of the total IV in the IV model), its `iv` and its `woe` table |
| `treatment.json` | the learned values of every treatment step, in order: a list of `{"step": name, "learned": values}` |
| `trials.csv` | with a `tune` section only: the table of trials, a row per trial with its number (`trial`), the value of each tuned hyperparameter, and its `score` on the validation rows |
| `log.txt` | the log: each row set's row count and target rate, the rows a split by dates left out, the treatment steps, the tuning (the number of trials, the best score and the best hyperparameters), the fit (with the monotonic directions enforced, the number of trees early stopping kept, and any setting not used), the calibration, then the lift table of the test rows and the main metric on all the test rows and on all the validation rows (see [Reading the results on the test rows](#reading-the-results-on-the-test-rows)); then, when an output of the evaluation failed, a line for each and their count |
| `failed_outputs.txt` | only when a metric, table or plot of the evaluation failed: the full traceback of each failure, after a line naming its output (see [What stops an experiment and what does not](#what-stops-an-experiment-and-what-does-not)). It is not the `traceback.txt` of a failed experiment |
| `coefficients.csv` | logistic regression and the scorecard only: one row for the intercept, named `(intercept)`, then one per feature the model was given, with the columns `feature` and `coefficient` |
| `points.csv` | the scorecard only: the points of each level of each feature, with the columns `feature`, `level`, `woe` and `points` (see [The scorecard's points](#the-scorecards-points)); read it with `pd.read_csv(path, keep_default_na=False)` so that a level such as an empty text reads back as it was written |
| `run_facts.yaml` | the run facts: what is needed to repeat the experiment and to know what it ran on (see [The run facts](#the-run-facts)) |

**Six files are rounded to 3 decimals as they are written**, so they read at a glance: `metrics.csv`, `metrics_key.csv`, `lift_by_decile.csv`, `top_shares.csv`, `confusion_matrix.csv` and `calibration_by_decile.csv`. The values a row is named by, `top_share` and `cut_value`, are settings and keep the value the settings give. `importance.csv`, `lightgbm_importance.csv`, `coefficients.csv`, `points.csv` and `trials.csv` are written as they are, since a small value there matters: an AUC drop of 0.0004 or a small coefficient would read as 0. Nothing else is rounded: the tables the functions return, such as the metrics table `run_experiment` returns, the run metrics logged to Snowflake, the log, the main metric line and a batch's closing table all keep full precision.

In a job, the record folder is on the job's disk, which is gone when the job ends: the job entry logs it, finished or failed, to a run of the project's Snowflake experiment, with the flattened settings, their hash and the all-rows metrics of each row set (see [Running a stage as a Snowflake job](jobs.md)).

An experiment run in an [experiment batch](batch.md) that fails keeps what it wrote before it failed, and adds `traceback.txt`, the traceback of its error, with a last line of `log.txt` naming it (see [A failed experiment](batch.md#a-failed-experiment)).

### The run facts

`run_facts.yaml` is written when the experiment ends, and holds, in this order:

| Fact | What it holds |
| --- | --- |
| `seed` | the experiment's seed, the `seed` setting |
| `split_seed` | the split seed, the `split.seed` setting, or `null` for a split by dates with a validation range, which has none |
| `git_commit` | the git commit passed to `run_experiment`, or `(none passed)` when none was |
| `python` | the version of Python, such as `3.12.6` |
| `packages` | the installed version of each runtime package `pyproject.toml` pins, by its name there; a test holds the list to the pins |
| `table` | the name of the table read, the `table` setting |
| `table_rows` | the row count of the table read: every row of the DataFrame handed in |
| `features` | the features the model was fitted on: the columns the treatment steps handed to the algorithm, in order |
| `feature_dtypes` | each of those features, in order, with its treated dtype's name, such as `category`, `int64` or `float64`: the register stage builds the model's signature from them (see [The signature](register.md#the-signature)) |
| `row_sets` | for the test, training and validation rows, in that order, their row count (`rows`) and target rate (`target_rate`) |
| `rows_left_out` | the row count of the rows a split by dates left out, in no date range or with a missing date; 0 for a random split |
| `started`, `ended` | the start and end times of the experiment, in UTC to the second, such as `2026-12-14T21:55:52+00:00` |
| `run_time_seconds` | the seconds from the start time to the end time, to a tenth of a second |

To score new rows, apply the learned values with the treatment steps' apply functions, in order, and predict with the model:

```python
import json, pickle

learned = json.load(open("records/base/treatment.json"))[0]["learned"]
model = pickle.load(open("records/base/model.pkl", "rb"))
predictions = model.predict_proba(pipeline.apply_categories(new_df[settings["features"]], learned))[:, 1]
```

With `calibrate` on, `model.pkl` is the calibrated model, so the same `predict_proba` gives the calibrated chances, with no calibration step. To read the model inside it, such as LightGBM's trees or the coefficients, take its base model:

```python
model = pickle.load(open("records/calibrated/model.pkl", "rb"))
predictions = model.predict_proba(pipeline.apply_categories(new_df[settings["features"]], learned))[:, 1]
base = pipeline.base_model(model)
```

For the WoE model or the IV model, apply the `woe` step and add up the weighted WoE by hand:

```python
import numpy as np

learned = json.load(open("records/woe/treatment.json"))[-1]["learned"]
model = json.load(open("records/woe/model.json"))
x = pipeline.apply_woe(new_df[settings["features"]], learned)
score = model["log_odds"] + sum(feature["weight"] * x[name] for name, feature in model["features"].items())
predictions = 1 / (1 + np.exp(-score))
```
