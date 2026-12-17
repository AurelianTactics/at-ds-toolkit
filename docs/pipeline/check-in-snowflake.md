# Checking the outputs in Snowflake by hand

Spec #164 (a GitHub issue) added outputs to every experiment: the lift table's new columns and lift interval, the cumulative gains, the top shares table, the confusion matrix, new metrics, LightGBM's built-in importance, `failed_outputs.txt`, and the test rows first in the log, the batch's closing table and the comparison table. CI checks them with no connection. This page runs them once in the owner's Snowflake account and saves everything to one local folder, so each output can be opened and checked by hand afterwards.

It is one PowerShell block to paste and leave running, then a checklist of what to open and what to look for.

## Before you run it

- **Run it from a checkout of the `lead-scoring-metrics` branch**, at the repo root. The submit command uploads the toolkit of the checkout it is run from, and copies the project folder from it, so a checkout of another branch runs the old code:

  ```powershell
  git switch lead-scoring-metrics
  git pull
  ```

- **The one-time setup is done**, as on [Running a stage as a Snowflake job](jobs.md#run-the-demo-project-as-jobs): the setup wizard, `projects/customer_churn/project.yaml` naming your objects, and the tables already written: `CUSTOMER_CHURN_RAW` (step 2), `CUSTOMER_CHURN` (step 3) and `CUSTOMER_CHURN_FEATURES_V1` (step 4), which every demo experiment reads.
- **Do not give `--skip-finished`.** It skips a settings file that already has a finished run with the same `settings_hash`. Since [ADR 0007](../adr/0007-resolved-settings-hold-every-default.md) the hash is taken of the resolved settings, every default filled in, so no run logged before that change matches, and the first `--skip-finished` batch after it runs every settings file once anyway. A run logged after it does match: once any batch has run the demo settings files, this one included, a batch with `--skip-finished` skips every experiment that finished, and they would not be run again. The block below leaves it out on purpose, so that each time it is run it runs all 11.

## What it costs

One batch job of every settings file of `projects/customer_churn/experiments/`: 11 experiments, run one after another on the project's compute pool, as in [Run an experiment batch as a job](jobs.md#run-an-experiment-batch-as-a-job). `tuned.yaml` among them runs 20 trials of Snowflake's Bayesian search, the longest of the 11. The job adds 11 runs to the Snowflake experiment `CUSTOMER_CHURN`, which stay there, and in the comparison table, like any other run (see [Removing what the jobs create](jobs.md#removing-what-the-jobs-create)). Reading the runs back and downloading their files are small reads, a few minutes at most.

## The block to run

Paste it into Windows PowerShell at the repo root. Give your connection's name in `$connection` if it is not `at_ds_toolkit`, as on the jobs page.

```powershell
# The connection of your Snowflake connection file.
$connection = "at_ds_toolkit"

# A dated folder for everything this check saves; records/ is ignored by git.
$out = "records\snowflake_check_$(Get-Date -Format yyyyMMdd_HHmm)"
New-Item -ItemType Directory -Force $out | Out-Null

# So Python's output reaches the screen and the files as it is printed, with its characters kept.
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# The time before the job, in UTC as run names are: every run whose name ends later is one of this job's.
$started = (Get-Date).ToUniversalTime().ToString("yyyyMMdd_HHmmss")

# 1. Submit the demo batch, every settings file of experiments/, wait for it, and save its whole log.
uv run python scripts/submit_job.py projects/customer_churn experiment experiments --connection $connection 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath "$out\job_log.txt"

# 2. Read the comparison table back as comparison.csv, and download each new run's files into runs\<run name>\.
$readBack = @'
import sys
from pathlib import Path

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import snowflake

connection, out, started = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
files = [
    "log.txt",
    "settings.yaml",
    "run_facts.yaml",
    "metrics.csv",
    "lift_by_decile.csv",
    "lift_by_decile.png",
    "cumulative_gains.png",
    "top_shares.csv",
    "confusion_matrix.csv",
    "calibration_by_decile.csv",
    "lightgbm_importance.csv",
    "lightgbm_importance.png",
    "failed_outputs.txt",
]
project = pipeline.read_settings("projects/customer_churn/project.yaml")
session = snowflake.connect(connection, project["database"], project["schema"])
experiment = project["snowflake_experiment"]
comparison_df = snowflake.read_comparison_table(session, experiment)
comparison_df.to_csv(out / "comparison.csv", index=False)
print(f"Saved the comparison table of {len(comparison_df)} runs as {out / 'comparison.csv'}.")
new_runs = [name for name in comparison_df["run_name"] if name[-15:] >= started]
print(f"{len(new_runs)} runs started after {started} UTC: {', '.join(new_runs)}")
for run_name in new_runs:
    folder = out / "runs" / run_name
    folder.mkdir(parents=True, exist_ok=True)
    for file_name in files:
        try:
            snowflake.download_run_file(session, experiment, run_name, file_name, folder)
        except Exception as error:
            print(f"{run_name} holds no {file_name}: {type(error).__name__}: {error}")
'@
$readBack | uv run python - $connection $out $started 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath "$out\read_back_log.txt"

Write-Output "Done: everything is in $out"
```

What it does:

1. Makes `records\snowflake_check_<date and time>\`.
2. Submits the demo batch as one job and waits for it, as on the jobs page. The submit command prints the job's log when the job ends, and `Tee-Object` shows it and saves it as `job_log.txt`, the Snowflake connector's warnings among it. The job ends `FAILED` when any experiment failed; the block goes on either way, so the failure can be read.
3. Pipes a short Python script to `uv run python -`, which uses the Snowflake module's own functions and no new Snowflake code: `connect`, `read_comparison_table`, which it saves as `comparison.csv`, and `download_run_file`, the call [the register stage](register.md) reads a run's file back with. It picks the runs that started after the job was submitted by the start time at the end of their names, and downloads each one's files into `runs\<run name>\`. `download_run_file` reads one named file at a time and the module has no call that lists a run's files, so the script asks every run for the same list; a run that does not hold a file gets one line, `... holds no ...`, in `read_back_log.txt`, and the rest go on. Expect those lines for `failed_outputs.txt` in every run and for `lightgbm_importance.csv` and `.png` in the four runs that are not LightGBM.

`download_run_file` puts a file in the run's folder, or in a `record\` folder inside it if Snowflake keeps the path it was logged under; each line `Read record/... back from the run ...` names one downloaded. The PowerShell output files, `job_log.txt` and `read_back_log.txt`, are saved as UTF-16, which Notepad, VS Code and `Select-String` read.

The same files can be seen in Snowsight with no download, under each run's "Artifacts" (see [What to look for in Snowsight](jobs.md#what-to-look-for-in-snowsight)).

## What to check

The 11 runs, by settings file: LightGBM fits `base`, `calibrated`, `drop_income`, `early_stopping`, `fewer_leaves`, `random_forest` (a random forest) and `tuned`; the other four are `iv`, `logistic`, `scorecard` and `woe`. Every demo file has the thresholds `[0.3, 0.5]`, no `top_shares` setting (so the top 1%, 5%, 10% and 25%), and `auc` as its main metric. The numbers below are those of the demo csv run in a notebook; on the tables the pull wrote they may differ a little.

A few checks in PowerShell, from the repo root, with `$out` still set (or set again to the folder's path):

```powershell
Select-String -Path "$out\job_log.txt" -Pattern "Failed and left out"          # nothing: no output failed
Select-String -Path "$out\job_log.txt" -Pattern "on the test rows: "            # 11 main metric lines, test first
Get-ChildItem "$out\runs" -Recurse -Filter failed_outputs.txt                    # nothing
Get-ChildItem "$out\runs" -Recurse -Filter lightgbm_importance.csv               # 7 files, LightGBM runs only
Get-ChildItem "$out\runs" -Recurse -Filter cumulative_gains.png                  # 11 files
```

### The job's log: `job_log.txt`

- [ ] For each of the 11 experiments, `Experiment k of 11: <file>.yaml`, then its log lines, ending with `The lift table of the test rows:`, the table, then `auc on the test rows: ..., on the validation rows: ... (the main metric).`, then `Logged the record to the run ... finished.` (see [Reading the results on the test rows](experiment.md#reading-the-results-on-the-test-rows)).
- [ ] The lift table in the log has the columns `decile n n_positive target_rate lift lift_low lift_high cumulative_share capture_rate cumulative_lift`, to three decimals; for `base`, decile 1 is about `104 65 0.625 2.498 2.114 2.845 0.100 0.250 2.498`.
- [ ] For `calibrated`, both read as for every other experiment, and are of its calibrated model: its main metric line beside `base`'s shows what calibration changed.
- [ ] No line `Failed and left out: ...` and no count of failed outputs at the end of any experiment.
- [ ] **The closing table**, at the end: a row per settings file in name order, `status` `finished` for all 11 (`tuned.yaml` too, as a job), the columns `test_value` then `validation_value`, then `run_time_seconds`, `error` and `run_name`; then `Job ... ended with status DONE.`

### Each run's `log.txt`: `runs\<run>\log.txt`

- [ ] Ends as the job's log does for that experiment: the test rows' lift table, then the main metric line, test rows first. It has no `Logged the record ...` line, which is printed after the log is logged.

### The lift table: `lift_by_decile.csv`

Open the test rows (`row_set` `test`) of a LightGBM run, such as `BASE_...`, then of `woe`, `iv` and `scorecard`, whose few distinct predictions are likeliest to tie.

- [ ] The columns `row_set, decile, n, share, n_positive, target_rate, lift, lift_low, lift_high, cumulative_n, cumulative_share, cumulative_n_positive, cumulative_target_rate, cumulative_lift, capture_rate` (see [The lift table](experiment.md#the-lift-table)).
- [ ] In every row, `lift` lies between `lift_low` and `lift_high`: `lift_low` < `lift` < `lift_high`, or `lift_low` = `lift` = 0 in a decile with no positive-class rows.
- [ ] The last decile of each row set: `cumulative_n` is the row set's rows, `cumulative_share` 1, `capture_rate` 1 and `cumulative_lift` 1.
- [ ] `capture_rate` rises from decile to decile and `cumulative_share` too.
- [ ] `share` is about 0.1 in each decile. Where it is not, ties moved rows: a tied group crossing a decile's edge goes whole into the later decile, and a decile left with no rows has no row, so a model whose highest prediction is shared by more than a tenth of the rows has no decile 1.
- [ ] By hand on one decile, with the formula of [the Wilson interval](experiment.md#the-wilson-interval-behind-the-lift-interval): `lift_low` and `lift_high` are its ends for `n_positive` of `n`, divided by the row set's baseline.

### The cumulative gains: `cumulative_gains.png`

- [ ] A curve per row set, each from 0 and 0 to 1 and 1, with a point at each decile's cumulative share of the rows, above a dashed line for a model no better than chance.
- [ ] The points match `capture_rate` against `cumulative_share` in `lift_by_decile.csv`.

### The top shares table: `top_shares.csv`

- [ ] A row per row set and top share, `0.01`, `0.05`, `0.1` and `0.25` in that order, with the columns `row_set, top_share, n, share, n_positive, target_rate, lift, lift_low, lift_high, capture_rate, mean_prediction` (see [Top shares and the confusion matrix](experiment.md#top-shares-and-the-confusion-matrix)).
- [ ] With no ties, the top share 0.1 is decile 1: the same `n`, `n_positive`, `lift`, `lift_low` and `lift_high` as decile 1 of `lift_by_decile.csv` for the same row set. Where they differ, the `share` of one or the other is not 0.1, from a tie.
- [ ] The top 1% holds at least 10 rows: on about 1,000 test rows, `n` is 10 or a little more, and its `share` above 0.01.
- [ ] `lift` lies between `lift_low` and `lift_high`, as in the lift table.
- [ ] `mean_prediction` beside `target_rate`: far apart, the chances given to the best rows cannot be believed. For `calibrated` the table is of its calibrated model, so set it beside `base`'s to see how far calibration moved the chances.

### The confusion matrix: `confusion_matrix.csv`

- [ ] A row per row set and threshold or top share: the thresholds `0.3` and `0.5` (`cut` `threshold`), then the four top shares (`cut` `top share`), with the columns `row_set, cut, cut_value, n, true_positives, false_positives, false_negatives, true_negatives`.
- [ ] In every row, the four counts add up to `n`.
- [ ] At `top share` 0.1, `true_positives` is `n_positive` of the top share 0.1 in `top_shares.csv`, and `true_positives + false_positives` is its `n`.
- [ ] At `threshold` 0.5, `true_positives / (true_positives + false_positives)` is `precision_at_0.5` in `metrics.csv` for the same row set.

### The metrics: `metrics.csv`

Filter to `segment` `(all rows)`. There is no `calibration` column: each metric is given once, `calibrated`'s of its calibrated model.

- [ ] Each row set has `f1_at_0.3`, `f1_at_0.5`, `accuracy_at_0.3`, `accuracy_at_0.5`, `accuracy_always_no`, `ece`, `target_rate_rises`, `lift_top_0.01`, `lift_top_0.05`, `lift_top_0.1`, `lift_top_0.25`, `capture_rate_top_0.01` and so on (see [Metrics](experiment.md#metrics)).
- [ ] `accuracy_always_no` is `1 - baseline`, and `accuracy_at_0.5` is read beside it: for `base` on the validation rows, about 0.787 against 0.784.
- [ ] `f1_at_0.5` is `2 * precision * recall / (precision + recall)` of `precision_at_0.5` and `recall_at_0.5`.
- [ ] `lift_top_0.1` and `capture_rate_top_0.1` are the `lift` and `capture_rate` of the top share 0.1 in `top_shares.csv`, and missing where that top share holds more rows than it asks for, as when a tie widened it.
- [ ] `ece` is `sum(n * abs(mean_prediction - target_rate)) / sum(n)` over the row set's deciles of `calibration_by_decile.csv`.
- [ ] `target_rate_rises` is the count of deciles in `lift_by_decile.csv` whose `target_rate` is higher than the decile before; a small number for a model that ranks well.
- [ ] The segments' levels have the same metrics, `calibrated`'s too, each once.

### The metrics on the run, and the comparison table: `comparison.csv`

- [ ] The columns start `run_name, hypothesis, algorithm, status, auc_test, auc_validation, lift_top_0.1_test, lift_top_0.1_validation, capture_rate_top_0.1_test, capture_rate_top_0.1_validation`, and every other metric follows in name order (see [How to read it](comparison.md#how-to-read-it)).
- [ ] The rows are ordered by `auc_test`, highest first, with failed runs and runs with it missing last.
- [ ] The 11 new runs have the new metrics, as in `ece_test`, `f1_at_0.5_test`, `accuracy_always_no_validation`, `target_rate_rises_test` and `capture_rate_top_0.25_training`, each equal to that run's `metrics.csv` (`(all rows)`); `calibrated`'s are those of its calibrated model, under the same names, with no `_calibrated` metrics. Runs logged before this work have them missing.

### LightGBM's built-in importance: `lightgbm_importance.csv` and `.png`

- [ ] In the 7 LightGBM runs only, and in none of `iv`, `logistic`, `scorecard` and `woe` (see [LightGBM's built-in importance](experiment.md#lightgbms-built-in-importance)).
- [ ] A row per column the model was given, the largest `gain` first, with the columns `feature`, `gain`, `splits` and `mean_abs_shap`.
- [ ] The plot has two panels, the gain on the left and the mean absolute SHAP value on the right, the features in the table's order.
- [ ] The random forest's `mean_abs_shap` values are of the same size as the gradient boosting runs', not about as many times larger as it has trees.

### Failures: `failed_outputs.txt`

- [ ] In no run. It is written only when a metric, table or plot of the evaluation failed (see [What stops an experiment and what does not](experiment.md#what-stops-an-experiment-and-what-does-not)); if one is there, it holds each failure's full traceback, and that run's `log.txt` names each with a `Failed and left out:` line.

### The run facts: `run_facts.yaml`

- [ ] `git_commit` is the commit of the checkout the block was run from, `git rev-parse HEAD`: the runs ran this branch's code.
