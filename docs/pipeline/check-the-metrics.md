# Running experiments and checking every metric

Two things on this page: the terminal commands that run the demo project's experiments on your machine, with no Snowflake, and print every metric of the all-rows metrics table in one table; then a checklist of every metric, so each can be checked by hand and understood.

The metrics are defined on [the experiment stage](experiment.md#metrics). This page says how to see them and what to look for. To run the same experiments as a Snowflake job instead, see [Checking the outputs in Snowflake by hand](check-in-snowflake.md).

## Run the experiments

Paste each block into PowerShell at the repo root. It takes about 40 seconds for the whole batch of 11 experiments.

**1. Run a batch.** It pulls and builds the features of the demo csv in memory, as the demo project's tests do, then runs every settings file of the folder one after another, each into its own record folder, as in [the experiment batch](batch.md).

```powershell
# A new folder for the records; records/ is ignored by git. A batch needs an empty or new folder.
$out = "records\local_$(Get-Date -Format yyyyMMdd_HHmm)"

$run = @'
import sys
from pathlib import Path

import pandas as pd

from at_ds_toolkit import pipeline

settings_path, records_folder = sys.argv[1], sys.argv[2]
project = Path("projects/customer_churn")
df = pd.read_csv("data/customer_churn.csv", converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
pulled = pipeline.run_pull(pipeline.read_settings(project / "pull.yaml"), df, project)
table = pipeline.run_features(pipeline.read_settings(project / "features.yaml"), pulled, project)
pipeline.run_batch(settings_path, table, records_folder)
'@
# For the whole batch; give "projects/customer_churn/experiments/base.yaml" in its place to run one experiment.
$run | uv run python - projects/customer_churn/experiments $out
```

The log of each experiment ends with the lift table of the test rows and the main metric. The closing table follows, a row per experiment. **`tuned.yaml` fails here, with one line, as it should:** it asks for Snowflake's Bayesian search, which only a job has (see [Tuning](experiment.md#tuning)). The other 10 finish. To run it here, copy the file, give the copy `search: random`, and run the copy.

**2. Print every metric.** One table for each row set, the test rows first: a row per metric, in the order of the metrics table, and a column per experiment, so any two can be read side by side. It reads each record's `metrics.csv`, the rows that are `(all rows)`, not a segment's. An experiment with `calibrate: true` has one column, like every other: its metrics are those of the calibrated model, which is its model. To see what calibration changed, read its column beside that of its `calibrate: false` twin, `calibrated` beside `base` in the demo.

```powershell
$show = @'
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

records_folder = Path(sys.argv[1])
frames = []
for folder in sorted(path for path in records_folder.iterdir() if path.is_dir()):
    if not (folder / "metrics.csv").exists():
        print(f"{folder.name}: no metrics.csv, it failed")
        continue
    metrics = pd.read_csv(folder / "metrics.csv", keep_default_na=False, na_values={"value": [""]})
    metrics = metrics[metrics["segment"] == "(all rows)"]
    frames.append(metrics.assign(experiment=folder.name))
all_metrics = pd.concat(frames)
for row_set in ["test", "validation", "training"]:
    rows = all_metrics[all_metrics["row_set"] == row_set]
    table = rows.pivot(index="metric", columns="experiment", values="value")
    print(f"\n== {row_set} rows ==")
    print(table.reindex(rows["metric"].unique()).round(3).to_string())
'@
$show | uv run python - $out
```

A `NaN` is a missing value, and is not always a fault: see [When a metric is missing](#when-a-metric-is-missing). The segments' metrics, the other rows of `metrics.csv`, are in `$out\<experiment>\metrics.csv`; filter its `segment` column.

**3. Open one record.** Everything an experiment writes is in `$out\<experiment>\` (see [The record](experiment.md#the-record)): the tables the checklist below checks a metric against (`lift_by_decile.csv`, `top_shares.csv`, `confusion_matrix.csv`, `calibration_by_decile.csv`, `importance.csv`), the plots, and `log.txt`.

```powershell
Get-ChildItem "$out\base"
Get-Content "$out\base\top_shares.csv"
Invoke-Item "$out\base\cumulative_gains.png"
```

## Reading order

1. **The test rows.** They judge a model. The tuning, the early stopping and the calibration were fitted on the validation rows, so they flatter those.
2. **The validation rows beside them.** A validation value well above the test value says the model fits the validation rows better than new rows.
3. **The training rows.** A training value far above the test value is overfitting: in the demo, `base` has a training AUC of 0.94 against 0.80 on the test rows, and the logistic regression 0.83 against 0.82.
4. **A calibrated experiment beside its twin**, `calibrated` beside `base`, to see what calibration moved: the chances should move (log loss, ECE and the mean prediction), and the ranking should not (AUC and the others that depend on the order only, apart from ties).

## When a metric is missing

A missing metric is by rule, not a failure, in these cases (see [What stops an experiment and what does not](experiment.md#what-stops-an-experiment-and-what-does-not)); a failure has its own line, `Failed and left out: ...`, in the log.

- **`precision_at_<t>`** is missing when no row has a prediction at or above `t`. In the demo, the IV model's chances are too low to reach 0.5, so its `precision_at_0.5` is missing, its `recall_at_0.5` and `f1_at_0.5` are 0 and its `accuracy_at_0.5` is `accuracy_always_no`.
- **`lift_top_<s>` and `capture_rate_top_<s>`** are missing when the top share holds more rows than it asks for: a tie widened it, or the 10-row minimum raised it. Isotonic calibration gives many rows the same prediction, so for an experiment with `calibration_method: isotonic` they are often missing where its `calibrate: false` twin gives them.
- **Every metric** of a row set or segment level with a single class, or of a segment level of fewer than `min_segment_rows` rows.

## The checklist

Each box is one thing to check. Work down it once on one experiment, `base` for the LightGBM and `logistic` for a model with coefficients, using the test rows of `metrics.csv` (`segment` `(all rows)`), then read the same rows in the table of step 2 for the others. The numbers in brackets are the demo's `base` experiment on its test rows. Lower is better where it says so; where nothing is said, higher is better, and a number with no direction only describes the rows.

### How well the model ranks the rows

These depend on the order of the predictions only, so a calibrated experiment has them as its `calibrate: false` twin does (apart from ties).

- [ ] **`auc`** [0.797]: the chance that a positive-class row is predicted higher than an other-class row. 0.5 is no better than chance, 1 a perfect ranking. The main metric of the demo project.
- [ ] **`gini`** [0.594]: is `2 * auc - 1`; check one by hand.
- [ ] **`ks`** [0.485]: the largest gap, over every cut-off, between the share of the positive class's rows and the share of the other class's rows predicted at or above it. 0 is no better than chance.
- [ ] **`average_precision`** [0.539]: the area under the precision-recall curve. Read it against the `baseline`, not against 0.5: a model no better than chance gets about the baseline [0.250]. `precision_recall.png` is its plot.

### How near the chances are to the target rates

- [ ] **`log_loss`** [0.466], lower is better: the mean of `-ln` of the chance the model gave each row's own class. It punishes a confident wrong chance hard.
- [ ] **`brier_score`** [0.149], lower is better: the mean of `(prediction - target) ** 2`.
- [ ] **`baseline`** [0.250]: the target rate of the rows, with no direction. It is `n_positive / n` in the same row of `metrics.csv`, and the row set's target rate in `log.txt` and `run_facts.yaml`.
- [ ] **`mean_prediction`** [0.226]: the mean prediction of the rows, with no direction. Beside the `baseline` it says whether the chances are too low or too high overall: the random forest's 0.257 is too high, and the IV model's 0.211 too low.
- [ ] **`ece`** [0.051], lower is better: the expected calibration error. Check one by hand from `calibration_by_decile.csv`: `sum(n * abs(mean_prediction - target_rate)) / sum(n)` over the row set's deciles. 0 is a model whose chances are the target rates seen in every decile. The deciles are those of the model's own predictions, the calibrated model's for `calibrated`.
- [ ] **`target_rate_rises`** [1], lower is better: the number of deciles whose target rate is higher than the decile before it. Count them in the `target_rate` column of `lift_by_decile.csv`. 0 is a model that puts the rows in a good order, decile by decile. For `calibrated` the deciles are the calibrated model's, so ties can make it differ from `base`'s.

### The model at a threshold

For each threshold of the `thresholds` setting, `[0.3, 0.5]` in the demo, a row is predicted positive when its prediction is at or above it. These are of the positive class only, the rows worth finding, so the many rows of the other class never flatter them.

- [ ] **`precision_at_<t>`** [0.521 at 0.3]: of the rows predicted positive, the share of the positive class. Missing when no row is.
- [ ] **`recall_at_<t>`** [0.669 at 0.3]: of the positive class's rows, the share predicted positive.
- [ ] **`f1_at_<t>`** [0.586 at 0.3]: `2 * precision * recall / (precision + recall)`, which is 0, not missing, when no row is predicted positive.
- [ ] **`accuracy_at_<t>`** [0.763 at 0.3]: the share of all the rows whose class the threshold gets right.
- [ ] **`accuracy_always_no`** [0.750]: `1 - baseline`, the accuracy of predicting the other class for every row, with no direction. **Read each `accuracy_at_<t>` beside it**: an accuracy near it says nothing about the model, however high it is.
- [ ] For one threshold, the four counts of the matching rows of `confusion_matrix.csv` (`cut` `threshold`) give the same numbers: `true_positives / (true_positives + false_positives)` is the precision and `true_positives / (true_positives + false_negatives)` the recall, and the four counts add up to `n`.

### The model at a top share

For each top share of the `top_shares` setting, `[0.01, 0.05, 0.1, 0.25]` when not given: the rows with the highest predictions, the leads a team would work.

- [ ] **`lift_top_<s>`** [2.498 at 0.1]: the target rate of the top share over the `baseline`. A lift of 2.5 means the top share holds 2.5 times the share of the positive class that rows in general do. It is the `lift` of the matching row of `top_shares.csv`, and with no ties the top 0.1 is decile 1 of `lift_by_decile.csv`. `lift_by_decile.png` is its plot by decile.
- [ ] **`capture_rate_top_<s>`** [0.250 at 0.1]: the share of all the positive class that the top share holds, what is elsewhere called recall @k. It is the `capture_rate` of the same row, and `cumulative_gains.png` is its plot.
- [ ] The `lift_top_<s>` of the smallest top share, `0.01`, is the noisiest: it holds about 10 rows on the test rows, so read its `lift_low` and `lift_high` in `top_shares.csv` before trusting a difference between two experiments.
- [ ] At the top share, `true_positives` of `confusion_matrix.csv` is `n_positive` of `top_shares.csv`.

### Checks across the metrics

- [ ] **Overfitting:** each of `auc`, `log_loss` and `lift_top_0.1` on the training rows against the test rows.
- [ ] **Choosing the winner:** the comparison table's order is by the main metric on the test rows, which makes the winner look a little too good; the closer the scores, the less the order means (see [Choosing between experiments](experiment.md#choosing-between-experiments)).
- [ ] **Segments:** the same metrics for each level of `plan` and of `tenure_months` in `metrics.csv`, to see where the model is weak. A level of fewer than 30 rows is missing every metric.
- [ ] **Calibration:** `calibrated` against `base`, its `calibrate: false` twin: the `mean_prediction` of the validation rows is close to their `baseline` (exactly, with `calibration_method: isotonic`), and `log_loss`, `brier_score` and `ece` improve on the validation rows, which calibration was fitted on, and less or not at all on the test rows.

### Where else the metrics are

- [ ] **The log:** `log.txt` ends with the main metric on the test rows and on the validation rows, and the lift table of the test rows.
- [ ] **The batch's closing table**, `batch.csv`: `test_value` and `validation_value` are the main metric.
- [ ] **A Snowflake run, and the comparison table:** every metric of the table above is logged as `<metric>_<row_set>`, such as `ece_test` and `lift_top_0.1_validation`, a calibrated experiment's under the same names (see [The comparison table](comparison.md)). Only a job logs to a run.
