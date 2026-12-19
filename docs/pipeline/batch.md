# The experiment batch

An experiment batch is a set of experiments run one after another, where an experiment that fails does not stop the ones after it. It runs every experiment settings file of a folder, or one settings file, with the same function, so a batch is no more work than one experiment.

```python
table = pipeline.run_batch("projects/customer_churn/experiments", data_df, "records/2026-12-14")
```

`run_batch(path, df, records_folder, git_commit=None, tuner=random_search)` takes the path of one experiment settings file or of a folder of them, the table as a pandas DataFrame, and the folder to write the records into, and returns the closing table. Every experiment of the batch runs on the DataFrame handed in. `git_commit` is passed to each experiment, for its [run facts](experiment.md#the-run-facts), and so is `tuner`, the function that tunes an experiment with a `tune` section (see [Tuning](experiment.md#tuning)): the plain random search, unless another is given, such as Snowflake's tuner. It imports no Snowflake, so it runs and is tested with no connection. To run a batch as one Snowflake job, logging each experiment to its own run as it ends, and to run it again skipping the experiments that finished, see [Run an experiment batch as a job](jobs.md#run-an-experiment-batch-as-a-job); to run one after its own pull and features stage, in one end-to-end run, see [Run an end-to-end run of a folder of experiments](jobs.md#run-an-end-to-end-run-of-a-folder-of-experiments). A finished run skips a settings file by the `settings_hash` of its resolved settings, which hold the defaults the file leaves out, so a changed default runs it again; the first `--skip-finished` batch after the resolved settings came to hold every default reruns every settings file once (see [Run it again with `--skip-finished`](jobs.md#run-it-again-with---skip-finished)).

## What it does, in order

1. **Finds the settings files.** Given a folder, every file in it ending `.yaml`, in name order, so the order is the one the folder shows; files in folders inside it are left out. Given one settings file, that file alone. The base file is a whole experiment, so it runs too, and the ablations have their baseline in the same batch.
2. **Makes the records folder.** It may exist, but only empty: a records folder that already holds files stops the batch before any experiment, so give each batch a new one. A path with no settings file or folder at it, and a folder with no `.yaml` file, stop the batch there too.
3. **Runs each experiment, one at a time.** It prints `Experiment 2 of 5: drop_income.yaml`, resolves the settings file with `resolve_experiment_settings`, which lays it over its base file, checks it and fills in every default (see [Resolving, checking and filling](settings.md#resolving-checking-and-filling)), and runs it with `run_experiment` (see [the experiment stage](experiment.md)). Each experiment writes its record into its own folder in the records folder, named for its settings file without `.yaml`: `drop_income.yaml` writes `drop_income/`.
4. **Prints and saves the closing table**, and returns it.

## A failed experiment

Each experiment runs inside its own `try`/`except`. An experiment that raises any error is failed, and the batch moves on to the next settings file. That includes a settings file that fails the [check of settings](experiment.md#what-it-does-in-order), a base file that cannot be read, and a [check before fitting](experiment.md#checks-before-fitting) that stops the experiment. An interrupt, such as Ctrl+C, still stops the whole batch. A metric, table or plot of the evaluation that fails does not fail the experiment: it is left out and logged, and the experiment is `finished`, with its `test_value` and `validation_value` missing when the main metric is what failed (see [What stops an experiment and what does not](experiment.md#what-stops-an-experiment-and-what-does-not)).

A failed experiment's record folder holds what the experiment wrote before it failed, and two things more:

| File | What it holds |
| --- | --- |
| `traceback.txt` | the traceback of the error, as Python prints it, so the record says why without the job's log |
| `log.txt` | its last line names the error, as in `The experiment failed: TypeError: Setting 'seed' must be a whole number, not '7'.` |

A settings file that fails the check of settings stops its experiment before the record's other files are written, so its folder holds only these two.

## The closing table

The batch ends with one table, a row per settings file in the order run. It is printed, saved as `batch.csv` in the records folder, beside the record folders, and returned:

| Column | What it holds |
| --- | --- |
| `settings_file` | the settings file's name, such as `drop_income.yaml` |
| `status` | `finished` or `failed` |
| `main_metric` | the experiment's `main_metric` setting, such as `auc`; missing when it failed |
| `test_value` | the main metric on all the test rows, from the experiment's metrics table as it is held in memory, at full precision, not from the rounded `metrics.csv`, in a notebook and in a job alike; of the calibrated model when `calibrate` is on, as it is the model (see [Calibration](experiment.md#calibration)); missing when it failed |
| `validation_value` | the same on all the validation rows, beside it so that overfitting shows: the validation rows chose the trials, the trees and the calibration, so a `validation_value` well above the `test_value` says the model fits them better than new rows; missing when it failed |
| `run_time_seconds` | the seconds the experiment took, failed or finished, to a tenth of a second |
| `error` | the first line of the error, after the name of its type; missing when it finished |

Read `test_value` to compare the experiments of a batch: the test rows judge a model, as they order the [comparison table](comparison.md). Choosing the best of many experiments on the same test rows still makes the winner look a little too good (see [Choosing between experiments](experiment.md#choosing-between-experiments)).

The demo project's `experiments/` folder runs as one batch: its base file, six ablations (one of them calibrated, and one, `tuned.yaml`, tuned by Snowflake's Bayesian search), the WoE model, the IV model, logistic regression and the scorecard. A test runs it on the demo csv and checks that every experiment finished but `tuned.yaml`, which the plain random search stops outside a job (see [Tuning](experiment.md#tuning)), so the batch shows a failure that stops none of the experiments after it; run as a job, every one finishes. Another test runs a folder with a failing settings file and checks that the others ran and that the closing table shows the failure.
