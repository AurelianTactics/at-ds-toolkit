# The comparison table

One function reads every run of a project's Snowflake experiment into one table, with a row per run. Snowsight compares five runs side by side; the comparison table puts dozens of experiments in one DataFrame, best first, to sort, filter and read in a notebook.

## Call it from a notebook

On your own machine, from the repo root, with the project settings naming the Snowflake experiment (see [Project settings](settings.md#project-settings)):

```python
from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import snowflake

project = pipeline.read_settings("projects/customer_churn/project.yaml")
session = snowflake.connect("at_ds_toolkit", project["database"], project["schema"])
comparison_df = snowflake.read_comparison_table(session, project["snowflake_experiment"])
comparison_df
```

Give your connection's name in place of `at_ds_toolkit`, or `None` for the default connection, as in [Running a stage as a Snowflake job](jobs.md#run-the-demo-project-as-jobs). A Snowflake experiment that does not exist yet is created, with no run, and the table is empty.

`read_comparison_table(session, snowflake_experiment, main_metric=None)` returns a pandas DataFrame and displays nothing.

## How to read it

For example, for four runs of the demo project:

| run_name | hypothesis | algorithm | status | auc_test | auc_validation | lift_top_0.1_test | lift_top_0.1_validation | capture_rate_top_0.1_test | capture_rate_top_0.1_validation | auc_training | ... |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DROP_INCOME_20261215_091000 | Income adds nothing. | lightgbm | finished | 0.80 | 0.74 | 2.9 | 2.6 | 0.30 | 0.27 | 0.90 | ... |
| BASE_20261215_090000 | | lightgbm | finished | 0.79 | 0.80 | | | | | 0.95 | ... |
| FEWER_LEAVES_20261215_093000 | Smaller trees overfit less. | lightgbm | finished | 0.77 | 0.81 | 2.7 | 3.0 | 0.28 | 0.31 | 0.88 | ... |
| TYPO_20261215_092000 | A typo stops the experiment. | lightgbm | failed | | | | | | | | ... |

The base run here was logged before the lift and the capture rate at the top shares were metrics, so it has them missing.

- **One row per run** of the Snowflake experiment, each experiment ever run in it, so a settings file run twice has two rows. A run is named by its settings file and its start time, in UTC.
- **`hypothesis`** is the experiment's `hypothesis` setting, missing for the base file, which has none. **`algorithm`** is its `algorithm` setting.
- **`status`** is the run's status, lower-cased: `finished`, `failed`, or `running` for an experiment still running.
- **Then the metrics** of the segment `(all rows)` of each row set, as they were logged to the run, each named by the metric then the row set by `logged_metric_name(metric, row_set)` in `record.py`, the one function that names them for the record and for this table. First come the main metric, the lift at the top 10% and the capture rate at the top 10%, each on the test rows and then on the validation rows: for a main metric of `auc`, `auc_test`, `auc_validation`, `lift_top_0.1_test`, `lift_top_0.1_validation`, `capture_rate_top_0.1_test` and `capture_rate_top_0.1_validation`. The test rows judge a model, and the validation rows beside them show overfitting. The top 10% is the comparison table's own choice, not tied to the default top shares, and its two names are built with `top_share_metric_name`. A run whose `top_shares` leave out 10% has those columns missing; a column that no run logged is left out, as the top 10% is when no run named it among its `top_shares`, and a main metric that is one of the two at the top 10% is shown once. Every other metric follows in name order, such as `auc_training`, `log_loss_test` and `log_loss_validation`. A run logged before a metric was added has that metric missing. A calibrated experiment's metrics are those of its calibrated model, which is its model, under the same names, so it is read beside its `calibrate: false` twin to see what calibration changed (see [Calibration](experiment.md#calibration)). The metrics are those of [the metrics table](experiment.md#metrics), with precision, recall, F1 and accuracy at each threshold, such as `precision_at_0.5_validation`.
- **A failed run is in the table**, with every metric missing, because a failed experiment logs no metric. Its traceback is in the run's `record/traceback.txt` (see [What a job does](jobs.md#what-a-job-does)). A run whose settings file could not be read logged no setting either, so its `hypothesis` and `algorithm` are missing too.
- **The rows are ordered best first** by the main metric on all the test rows, as in `auc_test`, by the main metric's direction, read from the one dict of directions in `evaluation.py` (see [Each metric's name and direction](experiment.md#each-metrics-name-and-direction)): highest first for a metric where higher is better, lowest first for one where lower is better, such as log loss, the Brier score, the ECE and the target rate rises. Runs with it missing, failed runs among them, come last. A main metric with no direction, such as the baseline, ranks nothing: the check of settings refuses it (see [`main_metric`](settings.md#main_metric)), and when one is given here, the rows keep the order the runs were read in.

The main metric is the runs' `main_metric` setting. When the runs name more than one, as when one ablation changes it, the function stops with a line naming them; give the one to order by:

```python
comparison_df = snowflake.read_comparison_table(session, project["snowflake_experiment"], main_metric="auc")
```

The test rows order the table, as they come first in an [experiment batch](batch.md)'s closing table and at the end of an experiment's log: inside an experiment they only judge a model, while the validation rows chose its trials, trees and calibration. Keeping the best of many runs by the same test rows still makes the winner look a little too good; a split by dates can name a later test range to check a candidate on fresh rows (see [Choosing between experiments](experiment.md#choosing-between-experiments)).

To see another setting beside the table, read every run's settings, by their dotted names, and join them on the run's name:

```python
settings_df = snowflake.read_run_settings(session, project["snowflake_experiment"])
comparison_df.merge(settings_df[["run_name", "hyperparameters.num_leaves"]], on="run_name")
```

Every setting is read back as text, as Snowflake stores it.

## How it is built

The Snowflake module reads, and a plain function builds ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)):

| Function | Where | What it does |
| --- | --- | --- |
| `read_run_statuses` | `snowflake.py` | Each run's name and status, from `SHOW RUNS IN EXPERIMENT`: snowflake-ml-python has no public call for a run's status, and reads it the same way itself. `SHOW RUNS` fails on a Snowflake experiment that does not exist, so it first creates one that is missing (`experiment_tracking`), as the other two do. |
| `read_run_settings` | `snowflake.py` | Each run's settings, a column per dotted name, from snowflake-ml-python's `list_params`. |
| `read_run_metrics` | `snowflake.py` | Each run's metrics, a column per metric, from snowflake-ml-python's `list_metrics`. |
| `read_comparison_table` | `snowflake.py` | Calls the three, then `comparison_table`. |
| `comparison_table` | `comparison.py` | Builds the table from the three DataFrames, with no connection. It is a public function of the package, `pipeline.comparison_table`. |

CI tests `comparison_table` on hand-built runs (`tests/pipeline/test_comparison.py`), and `read_comparison_table` on a Snowflake experiment that does not exist yet, with stand-ins for the session and Snowflake's tracking (`tests/data/pipeline_snowflake.py`); it has no connection for the rest.

## What the owner proves by running it

The proving job logged settings, metrics and files to a run, and read a file back, but never read a run's settings, metrics or status back. Run the notebook code above on the Snowflake experiment of [the demo project's job](jobs.md), with a finished run and a failed one in it (the `typo.yaml` run of [What to look for in Snowsight](jobs.md#what-to-look-for-in-snowsight)), and check:

- That `SHOW RUNS IN EXPERIMENT` gives each run's name in its `name` column and a JSON `metadata` column with its `status`, `FINISHED` for one run and `FAILED` for the other.
- That `list_params().to_pandas()` has a `run_name` column and a column per setting under its dotted name, with its case kept, such as `split.method` and `hypothesis`.
- That `list_metrics().to_pandas()` has a column per metric under its name, `precision_at_0.5_validation` among them, and the failed run's metrics missing.
- That the table's rows are ordered best first by `auc_test`, with the failed run last, and that `auc_test`, `auc_validation`, `lift_top_0.1_test`, `lift_top_0.1_validation`, `capture_rate_top_0.1_test` and `capture_rate_top_0.1_validation` come right after `status`, with a run logged before the top share metrics were added missing the four at the top 10%.
