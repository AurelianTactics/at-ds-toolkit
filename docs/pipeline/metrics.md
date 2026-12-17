# The metrics, and where to find them

What each metric of an experiment and each file of its record that holds metrics is, what a good or bad value looks like in general, and where to find it. The exact definitions are on the experiment stage: [Metrics](experiment.md#metrics) and [Evaluation tables and plots](experiment.md#evaluation-tables-and-plots).

## Where to look

- **The experiment's Snowflake run**: every metric of the table below, on all the rows of each row set and none of a segment's levels, logged to the run as a metric named `<metric>_<row_set>`, such as `auc_test` or `lift_top_0.1_validation`. Only a job logs a run. Snowsight shows them under the run's metrics, and the [comparison table](comparison.md) has a column for each.
- **A file of the record**: in the local record folder, the folder handed to `run_experiment` (in a batch, `<records folder>/<settings file name>/`), and on the logged run under `record/`, which Snowsight labels "Artifacts".

Read the test rows first: they judge a model, while the validation rows chose its trials, trees and calibration. Every file lists the row sets in the order test, training, validation. A value on the training rows far better than on the test rows is overfitting.

**Rounding.** `metrics.csv`, `metrics_key.csv`, `lift_by_decile.csv`, `top_shares.csv`, `confusion_matrix.csv` and `calibration_by_decile.csv` are rounded to 3 decimals as they are written. The metrics logged to the run keep full precision, so a logged metric can differ from its value in `metrics.csv` by up to 0.0005.

## The metrics

A threshold `t` is one of the `thresholds` setting; a top share `s` one of the `top_shares` setting, the top 1%, 5%, 10% and 25% when not given. Every metric is a row of `metrics.csv` for each row set and each segment level, and is logged to the run as `<metric>_<row_set>`; the **key metrics** are also in `metrics_key.csv`. "Where else" names the other places to see each.

| Metric | What it is | Good / bad in general | Where else |
| --- | --- | --- | --- |
| `auc` | The chance that a positive-class row is predicted higher than an other-class row. | Higher is better. 0.5 is no better than chance, 1 a perfect ranking. | `metrics_key.csv`; the legend of `roc.png` |
| `gini` | `2 * auc - 1`. | Higher is better. 0 is no better than chance, 1 a perfect ranking. | |
| `ks` | The largest gap, over every cut-off, between the share of the positive class's rows and the share of the other class's rows predicted at or above it. | Higher is better. 0 is no better than chance, 1 a perfect split. | |
| `log_loss` | The mean of `-ln` of the chance the model gave each row's own class. | Lower is better. Predicting the **baseline** for every row gives about 0.56 at a baseline of 0.25; a model should be well below that. | |
| `brier_score` | The mean of `(prediction - target) ** 2`. | Lower is better. Predicting the baseline `b` for every row gives `b * (1 - b)`, 0.1875 at a baseline of 0.25. | |
| `average_precision` | The area under the precision-recall curve. | Higher is better. A model no better than chance gets about the baseline, not 0.5; 1 is perfect. | `precision_recall.png` |
| `baseline` | The target rate of the rows. | No direction: it describes the rows. Row sets far apart make their other metrics hard to compare. | `metrics_key.csv`; the `baseline` column of `lift_by_decile.csv` and `top_shares.csv` |
| `mean_prediction` | The mean prediction of the rows. | Near the baseline is good. Above it, the chances are too high overall; below it, too low. | `calibration_by_decile.csv` by decile |
| `accuracy_always_no` | `1 - baseline`: the accuracy of predicting the other class for every row. | No direction: the bar every `accuracy_at_<t>` has to clear. | |
| `ece` | The expected calibration error: the gap between each decile's mean prediction and target rate, averaged with the deciles' rows as weights. | Lower is better. 0 means every decile's chances are its target rate. | `calibration_by_decile.csv` and `.png` |
| `target_rate_rises` | How many deciles have a higher target rate than the decile before them. | Lower is better. 0 means the target rate falls, or holds, all the way down the deciles. | `metrics_key.csv`; the `target_rate` column of `lift_by_decile.csv` |
| `precision_at_<t>` | Of the rows predicted at or above `t`, the share of the positive class. Missing when no row reaches `t`. | Higher is better. A model no better than chance gets about the baseline. | `confusion_matrix.csv` |
| `recall_at_<t>` | Of the positive class's rows, the share predicted at or above `t`. | Higher is better. It rises as `t` falls, while precision falls. | `confusion_matrix.csv` |
| `f1_at_<t>` | The harmonic mean of precision and recall at `t`. 0, not missing, when no row reaches `t`. | Higher is better. 1 is perfect. | `confusion_matrix.csv` |
| `accuracy_at_<t>` | The share of all the rows whose class `t` gets right. | Higher is better, but only above `accuracy_always_no`: near it, it says nothing about the model, however high. | `confusion_matrix.csv` |
| `lift_top_<s>` | The **lift** of the **top share** `s`: its target rate over the baseline. | Higher is better. 1 is no better than chance; 2 means the top share holds twice the share of the positive class that rows in general do. Missing when the top share holds more rows than it asks for (see below). | `metrics_key.csv`; `top_shares.csv` |
| `capture_rate_top_<s>` | The **capture rate** of the top share `s`: the share of all the positive class it holds. | Higher is better. A model no better than chance captures about `s`; 1 is all of it. Missing with the lift. | `metrics_key.csv`; `top_shares.csv`; `cumulative_gains.png` |

**A missing metric is not always a fault.** `lift_top_<s>` and `capture_rate_top_<s>` are missing when a tie widened the top share past the rows it asks for. Isotonic calibration gives many rows the same prediction, so for an experiment with `calibration_method: isotonic` they are often missing where its `calibrate: false` twin gives them; `top_shares.csv` still gives the row, with the share it actually holds. Every metric is missing for rows of a single class, and for a segment level of fewer than `min_segment_rows` rows. An output that failed has a `Failed and left out:` line in the log instead (see [What stops an experiment and what does not](experiment.md#what-stops-an-experiment-and-what-does-not)).

## The files that hold metrics

Each is in the local record folder and under `record/` on the logged run.

| File | What it shows | What good looks like | Where |
| --- | --- | --- | --- |
| `metrics.csv` | Every metric, a row per row set, segment, level and metric: the all-rows rows of the test, training and validation rows first, then the segments' levels. | Test values near the validation and training values; no segment level far weaker than the rest. | every record |
| `metrics_key.csv` | The **key metrics**: `auc`, `lift_top_<s>` and `capture_rate_top_<s>` for each top share, `baseline` and `target_rate_rises`, with a column per row set, the same values as the all-rows rows of `metrics.csv`. | As `metrics.csv`, read in a few lines. | every record |
| `confusion_matrix.csv` | At each threshold and top share: the true positives, false positives, false negatives and true negatives, then each as a share of the row set's rows. | Few false negatives at the cut you would work, and few false positives for the true positives gained. The four shares add up to 1. | every record |
| `importance.csv`, `importance.png` | The **importance** of each feature: how far the AUC on the test rows falls when its values are shuffled, with the spread of that fall. Not rounded. | A few features clearly above 0. A fall near 0 is a feature the model makes no use of; below 0 is noise. | every record |
| `lightgbm_importance.csv`, `lightgbm_importance.png` | The **built-in importance**: each column's gain, splits and mean absolute SHAP value on the test rows. Not rounded. | It agrees with `importance.csv`. A feature high here and low there was used in fitting more than it helps. | LightGBM records only |
| `calibration_by_decile.csv`, `calibration_by_decile.png` | Each decile's mean prediction beside its target rate. | The points on the dashed line, where the two are equal. | every record |
| `lift_by_decile.csv`, `lift_by_decile.png` | Each decile's rows, target rate, the baseline, lift and lift interval, and the same counted from decile 1 down, with the capture rate. | The lift falls from decile 1 to decile 10, and decile 1's `lift_low` is above 1. | every record; `log.txt` ends with the test rows' table and the main metric |
| `cumulative_gains.png` | The capture rate against the share of the rows worked, from the highest prediction down. | The curve far above the dashed line of a model no better than chance, and rising steeply at the start. | every record |
| `top_shares.csv` | Each top share's rows, target rate, the baseline, lift and lift interval, capture rate and mean prediction. | `lift_low` above 1, and the mean prediction near the target rate. | every record |
| `roc.png` | The ROC curve of each row set, with its AUC. | The curve towards the top left, far above the dashed diagonal, and the test curve near the training curve. | every record |
| `precision_recall.png` | The precision-recall curve of each row set, with its baseline as a dotted line. | The curve far above the dotted line. | every record |
| `class_predictions.png` | A histogram of each class's predictions, a panel per row set. | The two classes overlap little, the positive class to the right. | every record |

## See them on a fresh run

Once the setup of [Running a stage as a Snowflake job](jobs.md#run-the-demo-project-as-jobs) is done, this runs the demo project's base experiment as a job and logs it to a new run, `BASE_<start time>`:

```bash
uv run python scripts/submit_job.py projects/customer_churn experiment experiments/base.yaml --connection at_ds_toolkit
```

Give `experiments` in place of `experiments/base.yaml` to run every settings file of the folder as one batch, each to its own run.

## Reading results back

From a notebook, with a session from `snowflake.connect`, the Snowflake module reads them: `read_comparison_table` for every run's settings and logged metrics, best first, or `read_run_metrics` for the logged metrics alone; `download_run_file` downloads one file of a run's record at a time, such as `metrics_key.csv`. Or ask the agent for a script.
