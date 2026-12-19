# Settings

Each stage runs from its own yaml settings file. `read_settings(path)` reads a file into a plain dict with PyYAML's safe loader, and one plain function checks it against the known settings of its stage. A setting the check does not know stops the stage with one line that names it, so a typo is never silently ignored, and so does a missing setting that must be given. A test fails if the check accepts a setting that has no entry on this page.

Each entry starts by saying whether the setting is required. A required setting has no default: without it, the stage stops. An optional one says what is used when it is not given. A test fails if an entry does not start so, or calls optional a setting the check requires.

PyYAML reads yaml 1.1: `yes`, `no`, `on` and `off` are booleans, a date such as `2023-01-01` is a date, and a number in exponent form needs a dot to be a number (`1.0e-3`, not `1e-3`, which is text).

## Table names

Every table name a settings file gives, the experiment's `table`, the pull's `write_table` and the features stage's `read_table` and `write_table`, must be a plain upper-case Snowflake name: capital letters, digits and underscores, starting with a letter or an underscore, such as `CUSTOMER_CHURN`, `CHURN_2026` or `_STAGING`. Any other name, such as `customer_churn`, stops the check with one line, a ValueError, that names the setting and the name: `Setting 'table' must be an upper-case Snowflake table name: capital letters, digits and underscores, starting with a letter or an underscore, not 'customer_churn'.`

A table is written under its name as given, quoted, but read under it unquoted, which Snowflake reads in capitals; so `customer_churn` would be written as a table the features stage's `read_table: customer_churn` cannot find, and only an upper-case name is the same table both ways, the one Snowflake shows. The columns keep their case, so the demo project's columns stay in lower case.

## Experiment settings

`resolve_experiment_settings(path)` reads an experiment settings file and returns its resolved settings, in three steps (see [Resolving, checking and filling](#resolving-checking-and-filling)): the file's own settings are laid over those of its base file when it names one (see [Base files and overrides](#base-files-and-overrides)), then checked by `check_experiment_settings(settings)`, then given the default of each setting they leave out that has one, by `fill_experiment_defaults(settings)`. So an ablation is checked as the whole experiment it resolves to: a typo in it is named, and a setting neither it nor its base gives is missing.

Every setting below must be given, in the file or its base, but for `date`, `split.by`, `treatment_settings` with the settings under it, `early_stopping_rounds`, `monotonic`, `segments`, `min_segment_rows`, `thresholds`, `top_shares`, `calibrate`, `calibration_method`, `hypothesis`, `tune` and `scorecard` (whose own settings must be given when they are; `algorithm: scorecard` needs `scorecard`) and the three settings that only an ablation gives (`base`, `drop_features` and `add_features`). The settings of the `split` section hang on its `method`: each entry says which method takes it, and a setting of the other method, such as `test_rate` with `method: dates`, stops the experiment as an unknown setting does. A setting of the wrong type, such as a seed written `"7"`, raises a TypeError, but a setting that takes one of a list of values, such as `algorithm`, raises a ValueError for any value not in its list, and so does a `monotonic` direction; any other fault raises a ValueError. The demo project's base file, `projects/customer_churn/experiments/base.yaml`, gives every setting that must be given.

```yaml
table: CUSTOMER_CHURN_FEATURES_V1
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

### Resolving, checking and filling

An experiment's resolved settings are the settings it runs with, and the settings its record, its run and its hash say it ran with ([ADR 0007](../adr/0007-resolved-settings-hold-every-default.md)). `resolve_experiment_settings(path)` makes them in three steps, in this order:

1. **Resolving**: the settings file is laid over its base file, when it names one (see [Base files and overrides](#base-files-and-overrides)). No `base`, `drop_features` or `add_features` is left.
2. **Checking**: `check_experiment_settings(settings)` checks the settings, and stops at the first fault with one line that names the setting. A settings file that fails its check raises from `resolve_experiment_settings`, so nothing reads settings that have not passed it.
3. **Filling**: `fill_experiment_defaults(settings)` returns the settings with the default of each setting they leave out that has one. It runs after the check, so it trusts the settings' shapes, and filling settings that are already filled changes nothing.

The defaults filled in, each written once, beside the list of experiment settings, in `settings.py`:

| Setting | Filled in with | When |
|---|---|---|
| `thresholds` | `[]`, no thresholds | not given |
| `top_shares` | `[0.01, 0.05, 0.1, 0.25]` | not given |
| `segments` | `[]`, no segments | not given |
| `min_segment_rows` | `30` | not given |
| `calibrate` | `false` | not given |
| `calibration_method` | `sigmoid` | not given, and `calibrate` is `true` |
| `split.by` | the `key` | not given, and the split hashes rows: `method: random`, or `method: dates` with `validation: sample` |
| `treatment_settings` | `{}`, then the settings below of each step `treatment` lists; so always there, `{}` when no listed step takes a setting | not given |
| `treatment_settings.one_hot.top_n` | `10` | not given, and `treatment` lists `one_hot` |
| `treatment_settings.woe.n_buckets` | `10` | not given, and `treatment` lists `woe` |
| `treatment_settings.woe.top_n` | `10` | not given, and `treatment` lists `woe` |
| `treatment_settings.woe.edges` | `{}`, no edges given | not given, and `treatment` lists `woe` |

`hypothesis`, `tune`, `date`, `monotonic`, `early_stopping_rounds` and `scorecard` have no default: each switches something on by being given, so stays absent when not given. Every function that reads a setting reads it plainly, with no default of its own: the metrics table and the `one_hot` and `woe` steps take these values as arguments.

So a record's `settings.yaml`, the settings logged to its run and their `settings_hash` list the defaults a settings file leaves out, and a changed default changes the hash: `--skip-finished` then runs the settings file again (see [Run it again with `--skip-finished`](jobs.md#run-it-again-with---skip-finished)). A base file and an ablation that only repeats it resolve to the same settings and the same hash.

[The experiment stage](experiment.md)'s `run_experiment` checks and fills the settings it is given too, so settings written in code, such as a test's or a notebook's, get their defaults, and resolved settings pass through it unchanged.

### `table`

Required. The name of the table the experiment runs on, in the project's database and schema: a job reads it from Snowflake, and in an end-to-end run it must be the table the features stage writes. Called from Python, `run_experiment` is handed the table as a DataFrame. It is kept in the record. It must be a plain upper-case Snowflake name (see [Table names](#table-names)).

### `target`

Required. The column that holds the binary target: 0/1 integers or True/False, the positive class being 1 or True.

### `key`

Required. The column that identifies a row. Without `split.by`, it is the column the split hashes. It is never a feature or a segment: a [check before fitting](experiment.md#checks-before-fitting) stops an experiment that lists it among either.

### `date`

Required with a split by dates (`split.method: dates`), which reads it; optional otherwise, and when not given no column is read as a date. The column that holds each row's date: a datetime64 column with no time zone, with or without a time of day.

### `features`

Required. The columns the model is fitted on, as a list of one or more column names. Each must be a column of the table.

### `seed`

Required. The experiment's seed, a whole number, handed to the algorithm (the `random_state` of LightGBM and of logistic regression); it also seeds the shuffles of the importance table and the trials of the plain random search. It is apart from `split.seed`, so changing it changes the fit and keeps the row sets.

### `split`

Required. The section that says how the rows are assigned to the training, validation and test rows (see [Row sets](experiment.md#row-sets)). A mapping of the settings below.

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

Required. How the rows are split: `random`, each row by a hash of one column's value, or `dates`, each row by its date in the `date` column (see [Row sets](experiment.md#row-sets)).

### `split.seed`

Required with `method: random`, and with `method: dates` when `validation` is `sample`, as the hash samples the validation rows then; a split by dates with date ranges only takes none. The split's seed, a whole number, hashed with each value. Changing it changes every row set.

### `split.by`

Optional, the `key` when not given: the column whose value is hashed, such as a customer, so that all the rows of one customer land in the same row set. A missing value in it stops the experiment. With `method: random`, or with `method: dates` when `validation` is `sample`.

### `split.test_rate`

Required with `method: random`: the share of all rows that are test rows, a number above 0 and below 1. The share is near it, not exactly it.

### `split.validation_rate`

Required with `method: random`, and with `method: dates` when `validation` is `sample`. A number above 0 and below 1. With `method: random`, the share of the rows that are not test rows that are validation rows: with `test_rate: 0.2` and `validation_rate: 0.25`, about 20% of the rows are test rows, 20% validation rows and 60% training rows. With `method: dates` and `validation: sample`, the share of the rows of the training range that are validation rows. Either way the share is near it, not exactly it.

### `split.train`

Required with `method: dates`: the date range of the training rows, a list of its first and last day, such as `[2023-01-01, 2023-06-30]`. A range includes both of its ends, whatever the time of day of a row's date. The days are written as dates, unquoted, so that PyYAML reads them as dates; the last may not come before the first.

### `split.test`

Required with `method: dates`: the date range of the test rows, written as `split.train` is. It may not share a day with another range.

### `split.validation`

Required with `method: dates`: the date range of the validation rows, written as `split.train` is, or the word `sample`. With `sample`, the rows of the training range are hashed as the random split hashes rows, by `split.by` or the key with `split.seed`, and `validation_rate` of them become validation rows; `seed` and `validation_rate` must then be given. Ranges that share a day stop the experiment with one line that names them, so a row is never in two row sets.

### `algorithm`

Required. The algorithm fitted: `lightgbm`, `logistic` (logistic regression), `woe` (the WoE model), `iv` (the IV model) or `scorecard` (see [Algorithms](experiment.md#algorithms)). Logistic regression needs every feature numeric and none missing after the treatment steps, so its treatment usually lists `impute`, `scale` and `one_hot`; a feature that is not numeric, or a missing value, left after them stops the experiment with one line. The WoE model, the IV model and the scorecard need the `woe` treatment step as the last of the `treatment` steps; without it the experiment stops with one line. The scorecard needs the `scorecard` settings too, which scale its points. The WoE model and the IV model treat the features as independent, so when features are correlated their chances of the positive class are too extreme.

### `treatment`

Required. The treatment steps, by name, in the order they are learned and applied: a list, which may be empty, of `categories`, `impute`, `scale`, `one_hot` and `woe` (see [Treatment steps](experiment.md#treatment-steps)). Each step learns from the rows the steps before it left. `scale` skips the 0/1 columns of a `one_hot` step listed before it and leaves them as they were, so `one_hot` may come before or after `scale`.

### `treatment_settings`

Optional, every step taking its defaults when not given: a mapping of a treatment step's name to that step's own settings, below. Only `one_hot` and `woe` have settings; a step not given here takes its defaults, which the resolved settings hold for each step `treatment` lists, and for no other. `treatment_settings` is always in the resolved settings: as `{}` when no step `treatment` lists takes a setting and none is given, so that the experiment reads it plainly. A step's settings are checked whether or not `treatment` lists the step, but used only when it does.

```yaml
treatment: [woe]
treatment_settings:
  woe:
    n_buckets: 5
    top_n: 8
    edges: {tenure_months: [0, 6, 12, 24, 72]}
```

### `treatment_settings.one_hot.top_n`

Optional, 10 when not given: the number of top levels of each categorical feature that the `one_hot` step gives a 0/1 column of its own, a whole number of 1 or more. Every other level shares the feature's `(other)` column, named `<feature>__other`.

### `treatment_settings.woe.n_buckets`

Optional, 10 when not given: the most equal-frequency buckets the `woe` step makes of a numeric feature, a whole number of 1 or more. A numeric feature with this many distinct values or fewer has each value as a level. It is the `n_buckets` of `woe_table`.

### `treatment_settings.woe.top_n`

Optional, 10 when not given: the number of top levels the `woe` step keeps of a categorical feature, the rest being `(other)`, a whole number of 1 or more. It is the `top_n` of `woe_table`.

### `treatment_settings.woe.edges`

Optional, every feature's bucket edges learned from the training rows when not given: a mapping of a numeric feature to its bucket edges, two or more numbers, each above the one before, used by the `woe` step in place of the learned ones, so that the owner can make a feature's WoE monotonic. The first bucket takes its lowest edge too, a number below the first edge goes to the first bucket, and one above the last edge to the last. A feature named here that is not a numeric feature stops the experiment.

### `hyperparameters`

Required, and may be `{}`. A mapping handed to the algorithm unchanged, read against the algorithm's own documentation (for `lightgbm`, the arguments of `LGBMClassifier`; for `logistic` and `scorecard`, those of scikit-learn's `LogisticRegression`). It may not give a seed (`random_state`, `seed` or `random_seed`): the `seed` setting gives it. For `logistic` and `scorecard`, scikit-learn 1.9 warns that `penalty` is going: give `l1_ratio` (0 for L2, 1 for L1) and `C` instead. The WoE model and the IV model take no hyperparameters: give `{}`, or the log says that the ones given were not used. For `lightgbm`, `boosting_type: gbdt`, the default, is gradient boosting and `boosting_type: rf` is random forest, which needs rows or features sampled for each tree (`subsample` below 1 with `subsample_freq` above 0, or `colsample_bytree` below 1).

### `early_stopping_rounds`

Optional, for `lightgbm` gradient boosting; when not given, every tree of `n_estimators` is fitted. A whole number, 1 or more. Fitting stops once the validation rows' score has not improved for that many trees in a row, and the model keeps the trees up to its best score, so `n_estimators` becomes the most trees it may have. The score is LightGBM's metric, log loss unless the hyperparameters name another `metric`. The log gives the number of trees kept. Early stopping does not apply to a random forest or any boosting type but `gbdt`, nor to another algorithm: the setting is then not used, and the log says so.

### `monotonic`

Optional, for `lightgbm`; when not given, no feature is held to a direction. A mapping of feature to direction, 1 or -1, such as `{tenure_months: -1}`. LightGBM enforces it, so the predictions move only in that direction as the feature rises, other features held fixed. Each feature must be a listed feature, and a numeric one: a categorical feature cannot be held to a direction. Another algorithm does not use it, and the log says so, so a base file that carries it still works when an ablation changes the algorithm.

### `scorecard`

Required with `algorithm: scorecard`; optional otherwise, with no points when not given, and when given it is checked but not used, so a base file may give it and an ablation switch to the scorecard. The section of the three settings that scale the scorecard's points, below (see [The scorecard's points](experiment.md#the-scorecards-points)). A row's score is its points added up: `base_points` at `base_odds`, and `points_to_double_odds` more each time the odds double. The odds are those of the other class against the positive class, so **more points mean the positive class is less likely**. All three must be given in the section.

```yaml
algorithm: scorecard
treatment: [woe]
scorecard:
  base_points: 600
  base_odds: 50              # 50 rows of the other class for each row of the positive class
  points_to_double_odds: 20
```

With these settings, a row at odds of 50 to 1 scores 600 points, one at 100 to 1 scores 620, and one at 25 to 1 scores 580.

### `scorecard.base_points`

Required in the `scorecard` section. The score of a row at the base odds: any number, such as `600`.

### `scorecard.base_odds`

Required in the `scorecard` section. The odds of the other class against the positive class at which a row scores the base points: a number above 0. `50` means 50 rows of the other class for each row of the positive class, a chance of the positive class of 1 in 51.

### `scorecard.points_to_double_odds`

Required in the `scorecard` section. The points added each time the odds of the other class against the positive class double: a number above 0, such as `20`. A row with odds half the base odds scores that many points fewer than the base points.

### `segments`

Optional, `[]` when not given, so the metrics are only those of all the rows of each row set: the columns whose levels the metrics are repeated for, as a list of column names, which need not be features (see [Metrics](experiment.md#metrics)). Each must be a column of the table. A numeric column is bucketed by the level rules.

### `min_segment_rows`

Optional, 30 when not given: the fewest rows a level of a segment needs for its metrics, a whole number, 1 or more. A level with fewer rows gets missing metrics, and its row count is still shown. All the rows of a row set have no minimum.

### `thresholds`

Optional, `[]` when not given, so there are none: the thresholds to give precision, recall, F1 and accuracy at, as a list of numbers above 0 and below 1, none named twice. A row is predicted to be of the positive class when its prediction is at or above the threshold. Each adds the metrics `precision_at_<threshold>`, `recall_at_<threshold>`, `f1_at_<threshold>` and `accuracy_at_<threshold>`, such as `f1_at_0.5` (see [Metrics](experiment.md#metrics)), and a row for each row set in the confusion matrix (see [Top shares and the confusion matrix](experiment.md#top-shares-and-the-confusion-matrix)).

### `top_shares`

Optional, `[0.01, 0.05, 0.1, 0.25]` when not given: the top shares to read the model at, the top 1%, 5%, 10% and 25% of each row set by default, as a list of numbers above 0 and below 1, none named twice. Name your team's real capacity here when you know it, such as `[0.03]` for a team that works 3% of the leads. An empty list, `[]`, gives none. Each top share adds a row for each row set to `top_shares.csv` and to `confusion_matrix.csv`, and the metrics `lift_top_<share>` and `capture_rate_top_<share>`, such as `lift_top_0.1` (see [Top shares and the confusion matrix](experiment.md#top-shares-and-the-confusion-matrix)). A fault, such as `[0.1, 1]` or a share named twice, stops the experiment before any file is written, with one line that names the setting.

### `tune`

Optional; when not given, the experiment just fits, with the `hyperparameters` as given. The section that asks for tuning, a mapping of the four settings below, each required in it. With it, each trial draws the hyperparameters of `tune.ranges`, is fitted on the training rows, with early stopping when `early_stopping_rounds` applies, and is scored on the validation rows by `tune.metric`; the trial with the best score gives its hyperparameters, and the model is one more fit with them (see [Tuning](experiment.md#tuning)). A hyperparameter that is not tuned keeps its value from `hyperparameters`, and a tuned one replaces it. The record holds the table of trials as `trials.csv`.

```yaml
tune:
  metric: auc
  trials: 30
  search: random
  ranges: {num_leaves: [15, 255], learning_rate: [0.01, 0.2]}
```

The WoE model and the IV model have nothing to tune: a `tune` section with `algorithm: woe` or `iv` stops the experiment with one line.

### `tune.metric`

Required in the `tune` section. The metric that scores each trial on the validation rows: `auc`, `gini`, `ks` or `average_precision`, where higher is better, or `log_loss` or `brier_score`, where lower is better (see [Metrics](experiment.md#metrics)). These six are the list `TUNE_METRICS` in `evaluation.py`, and tuning reads each one's direction from the one dict of directions there (see [Each metric's name and direction](experiment.md#each-metrics-name-and-direction)). The baseline, the mean prediction, `accuracy_always_no`, `ece` and `target_rate_rises` cannot score a trial, nor can any metric at a threshold, nor the lift or the capture rate at a top share. It may differ from `main_metric`.

### `tune.trials`

Required in the `tune` section. The number of trials, a whole number, 1 or more. Each trial is one fit, so the experiment takes about that many times as long as one fit.

### `tune.search`

Required in the `tune` section. How the trials' hyperparameters are drawn: `random` or `bayes`. With `random`, each trial draws each hyperparameter at random from its range, apart from the other trials, from the experiment's `seed`, so the same settings and seed give the same trials. `bayes` is Snowflake's Bayesian search, which picks each trial from the scores of those before it; it runs only on Snowflake, and the plain random search that tunes outside Snowflake stops with one line when asked for it. It draws every range as a number, so a hyperparameter whose range is two integers is rounded to the nearest integer inside the trial, and it takes no seed, so its trials differ each time the experiment runs. Which tuner runs where is under [Tuning](experiment.md#tuning).

### `tune.ranges`

Required in the `tune` section. A mapping of hyperparameter to range, for one or more hyperparameters: each range is a list of two numbers, a low and a high, the low no higher than the high, such as `num_leaves: [15, 255]`. Two integers give integers, low and high included; any other range gives numbers drawn evenly between the two, so write `[1, 10]` for a whole number from 1 to 10 and `[1.0, 10.0]` for any number between. A tuned hyperparameter need not be in `hyperparameters`, and may not be the seed (`random_state`, `seed` or `random_seed`).

### `calibrate`

Optional, `false` when not given: whether the experiment calibrates its model, `true` or `false`. With `true`, after the model is fitted, with tuning and early stopping unchanged, it is wrapped in scikit-learn's `CalibratedClassifierCV` around the model frozen, fitted on the validation rows only, and that calibrated model is the model: it is saved in the record as `model.pkl`, and its `predict_proba` gives calibrated chances. Every metric, table and plot is of the calibrated model (see [Calibration](experiment.md#calibration)); to see what calibration changed, compare with the same experiment with `calibrate: false`. Calibration is offered for `lightgbm` and `logistic` only. The WoE and IV models are plain dicts, which scikit-learn's calibration cannot wrap, and a scorecard's points are worked out from its coefficients, so they would stop adding up to the calibrated chance. `calibrate: true` with `woe`, `iv` or `scorecard` stops the experiment with one line, as in `Setting 'calibrate' cannot be true for algorithm 'scorecard': only 'lightgbm', 'logistic' can be calibrated.`; `calibrate: false`, or `calibrate` left out, is accepted for every algorithm.

### `calibration_method`

Optional, `sigmoid` when not given: how the calibration is fitted, by scikit-learn's own methods, `sigmoid`, Platt scaling, which keeps the order of the predictions, or `isotonic`, a step line of the target rates that never falls as the model's score rises (see [Calibration](experiment.md#calibration)). It is checked whatever `calibrate` says, but used only when `calibrate` is `true`, so a base file may give it with `calibrate: false` and an ablation switch calibration on. Its default is filled into the resolved settings only when `calibrate` is `true`, so a record never names a method for a model that was not calibrated.

### `main_metric`

Required. The metric the log reports on all the test rows and on all the validation rows, and the closing table of a [batch](batch.md#the-closing-table) gives as `test_value` and `validation_value`: one of the metrics table's metrics for which higher, or lower, is better, `auc`, `gini`, `ks`, `log_loss`, `brier_score`, `average_precision`, `ece` or `target_rate_rises`, or precision, recall, F1 or accuracy at a threshold the `thresholds` setting names, such as `precision_at_0.5` or `f1_at_0.5`, or the lift or the capture rate at a top share the `top_shares` setting names, or its default names, such as `lift_top_0.1`. A main metric must have a direction (see [Each metric's name and direction](experiment.md#each-metrics-name-and-direction)): `baseline`, `mean_prediction` and `accuracy_always_no` only describe the rows, so the check refuses them with one line, as in `Setting 'main_metric' must be a metric for which higher, or lower, is better, not 'baseline', which only describes the rows.` Any other value stops the experiment with one line too. The [comparison table](comparison.md) puts runs in order by it on the test rows, by its direction: highest first, or lowest first for `log_loss`, `brier_score`, `ece` and `target_rate_rises`, which are better low. With `calibrate` on, it is the metric of the calibrated model, which is the model.

### `hypothesis`

Optional; when not given, the experiment has no hypothesis. One line of text that says what the experiment is for, such as `Income adds nothing once tenure and plan are known.` It is kept in the record's resolved settings. An ablation never takes its base file's hypothesis: without a `hypothesis` of its own, it has none.

### `base`

Optional; when not given, the settings file is a whole experiment by itself. The path of the base file, relative to the settings file that names it, such as `base.yaml` or `../base.yaml`. The settings file then holds only the settings that differ from the base (see [Base files and overrides](#base-files-and-overrides)). The base file must not name a base of its own. There is no `base` in the resolved settings.

### `drop_features`

Optional, in a file that names a `base`; when not given, no feature of the base is removed. A list of features to remove from the base file's `features`. Each must be in the base's list; one that is not stops the experiment with one line that names it. It may not be given with `features`. There is no `drop_features` in the resolved settings.

### `add_features`

Optional, in a file that names a `base`; when not given, no feature is added. A list of features to add at the end of the base file's `features`, in the order given. None may be in the base's list already; one that is stops the experiment with one line that names it. It may not be given with `features`, but may be with `drop_features`, which is applied first. There is no `add_features` in the resolved settings.

## Base files and overrides

An experiment settings file may name one base file and hold only the settings that differ from it, so that an ablation reads as its hypothesis:

```yaml
base: base.yaml
hypothesis: Income adds nothing once tenure and plan are known.
drop_features: [income]
```

- **One level of base.** A base file is a whole experiment by itself and runs as one. A base file that names a base of its own stops the experiment with one line, so the settings that ran are never at the end of a chain.
- **A mapping merges key by key, at any depth.** `hyperparameters: {num_leaves: 7}` changes `num_leaves` and keeps every other hyperparameter of the base, and `split: {seed: 12}` changes the split's seed and keeps its rates.
- **A `split` that gives another `method` or `validation` replaces the base's whole.** When the file's `split` gives a `method`, or a `validation`, that differs from the base's, the file's `split` is the whole split and none of the base's is kept. A `validation` differs when it is another value or the base's split gives none: `validation: sample` over a range, one validation range over another, or any `validation` over a base's `method: random`. Such a `split` gives every split setting its method and validation take: `method: dates` over a base's `method: random`, whose `test_rate` a date split does not take, gives `train`, `test` and `validation` too, and a new validation range gives `train` and `test` again. When the file's `split` gives neither, or gives the base's own, it merges key by key as any mapping does.
- **A list replaces the base's list whole.** `treatment: []` leaves no treatment step, and `features: [plan, tenure_months]` fits on those two features only, so the result is never a mix the owner did not write. Any other value, such as `seed: 8`, replaces the base's value.
- **`drop_features` and `add_features` change the base's features** without repeating the whole list: the dropped features are removed, then the added ones put at the end.

The settings laid over the base, with no `base`, `drop_features` or `add_features` left in them, are what the check sees; with their defaults filled, they are the resolved settings the record holds, so the record stays exact after the base file is edited. The demo project's `experiments/` folder holds its base file, six ablations of it, and four whole settings files of the other algorithms: `logistic.yaml`, `woe.yaml`, `iv.yaml` and `scorecard.yaml`.

## Pull settings

`check_pull_settings(settings)` checks a pull's settings; [the pull stage](pull.md) runs it first. Every setting below must be given but `limit_rows`. A value of the wrong type, or empty text, raises a TypeError; an unknown or a missing setting, a table name that is not upper case, a row limit below 1 or a `limit_rows` above `max_rows`, a ValueError. The demo project's `projects/customer_churn/pull.yaml` gives every required one.

```yaml
sql: pull.sql
treatment_functions: [drop_duplicate_rows, drop_reused_customer_ids, mark_sentinels_missing, tidy_referral_source]
write_table: CUSTOMER_CHURN
overwrite: false
max_rows: 10000
pii_columns: [full_name, email, phone, dob, contact]
not_pii: []
```

### `sql`

Required. The name of the pull's SQL file, in the project folder, or in a folder of it, such as `sql/pull.sql`. A name that leaves the project folder, by `..` or by an absolute path, stops the job before it is submitted with one line, so that a pull runs only SQL that belongs to its project (see [Job rules](jobs.md#job-rules)). The SQL in the file must be one select that passes the SQL rule (see [The SQL rule](pull.md#the-sql-rule)).

### `treatment_functions`

Required. The treatment functions, by name, in the order they are applied: a list, which may be empty. Each is a function of the project's `functions.py` that takes a DataFrame and returns a DataFrame. A name that is not a function of that file stops the pull with one line that names it.

### `write_table`

Required. The name of the table the pull writes its treated rows to. It must be a plain upper-case Snowflake name (see [Table names](#table-names)).

### `overwrite`

Required, with no default, so that replacing a table is always written down: `true` or `false`. With `false`, the pull stops when `write_table` already exists, so data other experiments ran on is never silently replaced ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)); with `true`, it replaces the table, but only when the table's table stamp names this pull's settings file: a table another settings file wrote, or one with no table stamp, is never replaced (see [The table stamp](jobs.md#the-table-stamp)). The job checks the rule before it runs the SQL (see [Running a stage as a Snowflake job](jobs.md#what-a-job-does)).

### `max_rows`

Required, with no default, so that every pull has a size you chose: a whole number, 1 or more. A pull whose SQL returns more rows than this stops with one line giving the limit, before any treatment function runs and before anything is written; it never cuts the rows to fit. Every pull prints its row count against it, so you see a pull nearing its limit (see [Row limits](pull.md#row-limits)).

### `limit_rows`

Optional: when not given, the pull takes every row its SQL returns, up to `max_rows`. A whole number, 1 or more, and not above `max_rows`. When given, the pull takes only that many rows, for a try with the same SQL file: whichever rows Snowflake returned first, not a random sample. The pull prints that its rows are a subset, and its table's table stamp records `limit_rows` (see [Row limits](pull.md#row-limits)).

### `pii_columns`

Required, with no default: the pull's PII columns, by name, a list, which may be empty. Each is dropped after the treatment functions, so a treatment function can still read one, and before the rows are written or handed on, so it never reaches a table (see [PII columns](pull.md#pii-columns)). A name the treated rows do not have stops the pull with one line that names it, so a misspelt name never leaves a PII column in.

### `not_pii`

Required, with no default: the columns that look like PII and are not, by name, a list, which may be empty. The pull stops on any column left after `pii_columns` is dropped that looks like PII and is not in this list (see [PII columns](pull.md#pii-columns)). A name the treated rows do not have stops the pull with one line that names it.

## Features settings

`check_features_settings(settings)` checks the features stage's settings; [the features stage](features.md) runs it first. Every setting below must be given, and the faults raise as the pull's do. The demo project's `projects/customer_churn/features.yaml` gives them all.

```yaml
read_table: CUSTOMER_CHURN
feature_functions: [add_channel_and_offer, add_days_to_last_update]
write_table: CUSTOMER_CHURN_FEATURES_V1
overwrite: false
```

### `read_table`

Required. The name of the table the features stage reads, such as the table a pull wrote; in an end-to-end run it must be the pull's `write_table`. It must be a plain upper-case Snowflake name (see [Table names](#table-names)).

### `feature_functions`

Required. The feature functions, by name, in the order they are applied: a list, which may be empty. Each is a function of the project's `functions.py` that takes a DataFrame and returns a DataFrame, and fits nothing. A name that is not a function of that file stops the stage with one line that names it.

### `write_table`

Required. The name of the table the features stage writes, which an experiment's `table` then names. A new set of features gets a new name, such as `CUSTOMER_CHURN_FEATURES_V2`, so the experiments that ran on the old one can still be repeated. It must be a plain upper-case Snowflake name (see [Table names](#table-names)), and not the table `read_table` names, as the stage would replace the table it reads: `Setting 'write_table' must not be CUSTOMER_CHURN, the table 'read_table' names: the features stage would replace the table it reads.`

### `overwrite`

Required, with no default, as for the pull: `true` or `false`. With `false`, the stage stops when `write_table` already exists, before it reads `read_table`; with `true`, it replaces the table only when the table's table stamp names this features settings file (see [The table stamp](jobs.md#the-table-stamp)).

## Project settings

A project's settings file, `project.yaml` in the project folder, holds what every stage of the project shares on Snowflake, so it is written once. `check_project_settings(settings)` checks it; [the submit command and the job entry](jobs.md) read it with `read_project_settings(project_folder)`, which runs the check. Every setting below must be given, as text; an unknown or a missing setting raises a ValueError, and a value that is not text, or is empty, a TypeError. Each setting that names a Snowflake object, `database`, `schema`, `source_database`, `compute_pool`, `snowflake_stage` and `snowflake_experiment`, must be a plain upper-case Snowflake name, as a table name must (see [Table names](#table-names)), so that no setting can carry SQL into a statement; any other text, such as `at_ds_toolkit` or `DB.PIPELINE`, raises a ValueError that names the setting. `runtime` keeps its own check, and `keep_rows` must be one of the values its entry gives. The demo project's `projects/customer_churn/project.yaml` gives them all, with the names the Snowflake setup wizard (`scripts/setup_snowflake.sh`) offers.

```yaml
database: AT_DS_TOOLKIT
schema: PIPELINE
source_database: AT_DS_TOOLKIT
compute_pool: AT_DS_TOOLKIT_POOL
snowflake_stage: CUSTOMER_CHURN_JOBS
runtime: "3.1"
snowflake_experiment: CUSTOMER_CHURN
keep_rows: tables
```

No setting gives an account, a user, a password or a key: the connection comes from the owner's own Snowflake connection file (`~/.snowflake/connections.toml`), so a project can be committed safely. A setting such as `password` stops the job as any unknown setting does.

### `database`

Required. The database every stage of the project works in: where its tables are read and written, its jobs run, and its Snowflake experiment is kept. It must be the database the connection in the user's connection file names: the submit command stops, before anything is uploaded, when the two differ, and a job stops when its own database is not this one (see [The session check](jobs.md#the-session-check)).

### `schema`

Required. The schema, in `database`, that every stage of the project works in.

### `source_database`

Required. The one database, beside `database`, that a pull's SQL may read source tables from, such as `DEVELOP`. Every table a pull's SQL reads must be named in full, as `DATABASE.SCHEMA.TABLE`, and its database must be this one or `database`: any other is refused before the job is submitted and again inside the job (see [The SQL rule](pull.md#the-sql-rule)). The demo project's source table, the demo csv loaded once as `CUSTOMER_CHURN_RAW`, is in the data science database itself, so its `source_database` is `AT_DS_TOOLKIT`, the same as its `database`. Reading another database is a change to this setting and to the role's grants, not to the code ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)).

### `compute_pool`

Required. The compute pool each job of the project runs on, such as a one-node pool of the `CPU_X64_S` instance family.

### `snowflake_stage`

Required. The Snowflake stage, in `database` and `schema`, that each job's code is uploaded to: the project folder, the job entry and the toolkit. It is created when it is missing.

### `runtime`

Required. The runtime each job of the project names, such as `"3.1"` for Snowflake Container Runtime 3.1, so that a job never moves to a newer runtime on its own ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)). Write it in quotes: PyYAML reads `3.1` without quotes as a number, which the check refuses.

### `snowflake_experiment`

Required. The Snowflake experiment, in `database` and `schema`, that holds the project: each experiment of the project is logged to it as a run. It is created when it is missing.

### `keep_rows`

Required, with no default, so whether rows of real data rest in a table is always a choice the user made ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). One of:

- `tables`: the pull's and the features stage's tables are kept, as transient tables. Each stage can then run as a job of its own and read the table the stage before wrote, and the tables can be read later. A transient table lasts until it is dropped, as any table does; once it is dropped or replaced, its rows are gone within a day and cannot be brought back, only pulled again. The demo project has `tables`.
- `temporary_tables`: the pull's and the features stage's tables are written as temporary tables, which Snowflake removes when the job's session ends, so no script has to drop anything. Only an end-to-end run, and the register stage, which reads a run and no table, may be submitted: a pull, a features stage, an experiment or an experiment batch submitted alone is refused, before the submit command connects and again in the job, with one line that says to submit an end-to-end run. A temporary table gets no table stamp, and a name any table of the schema already has, kept or not, is refused, as a temporary table of that name would hide it for the job's session.
- `none`: no table is written at all. In an end-to-end run the pull hands its rows to the features stage, and the features stage its rows to the experiment, or to each experiment of a folder, in the job's memory, and no table is read but the pull's source. Only an end-to-end run and the register stage may be submitted, as under `temporary_tables`. The table names stay in the settings files and are still checked to match from stage to stage, so the same settings files run under every value. The rows an experiment sees keep pandas' dtypes, which may differ from those Snowflake gives back from a table (see [`keep_rows`](jobs.md#keep_rows-whether-the-tables-remain)).

Any other value raises a ValueError naming the three. The submit command prints the value a job runs with and which tables will remain after it, and asks for the typed name only under `tables`, or before the register stage (see [The approval prompt](jobs.md#the-approval-prompt)).

## Register settings

`check_register_settings(settings)` checks the register stage's settings; [the register stage](register.md) runs it first, before it calls Snowflake. Every setting below must be given, as a plain Snowflake name: ASCII letters, digits and underscores, not starting with a digit. An unknown or a missing setting raises a ValueError, a value that is not text, or is empty, a TypeError, and text that is not a plain name a ValueError. The demo project's `projects/customer_churn/register.yaml` gives them all, with a run name to replace by your own.

```yaml
run: TUNED_20261216_185125
model_name: CUSTOMER_CHURN
version_name: V1
```

The Snowflake experiment the run is in is the project's, its [`snowflake_experiment`](#snowflake_experiment), and the model is registered in the Snowflake Model Registry of the project's `database` and `schema`.

### `run`

Required. The name of the finished run, of the project's Snowflake experiment, whose fitted model is registered, as Snowsight shows it, such as `TUNED_20261216_185125`. Snowflake reads it in upper case. A run that failed, that is not finished, or that the Snowflake experiment does not hold stops the stage with one line, and so does a run that fitted a WoE model or an IV model, which this version cannot register.

### `model_name`

Required. The name of the model in the Snowflake Model Registry, such as `CUSTOMER_CHURN`. A new name makes a new model; a name the Model Registry already holds adds a version to that model.

### `version_name`

Required. The name of the version the run's model is registered as, such as `V1`. A model's versions each have their own name: a version name the model already has stops the stage in the Model Registry. Write it with a letter first: `1` is read by PyYAML as a number, and `"1"` starts with a digit, so both are refused.
