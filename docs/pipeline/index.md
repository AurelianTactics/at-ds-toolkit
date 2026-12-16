# Training pipeline

The training pipeline turns a table into a model to keep: it fits and evaluates models against a binary target, one experiment at a time, and writes a record of each. It is one pandas-only package:

- `at_ds_toolkit.pipeline` for pandas DataFrames

The whole design is spec #133 (a GitHub issue), with its decisions in ADRs [0004](../adr/0004-rows-are-assigned-to-row-sets-by-a-hash.md), [0005](../adr/0005-every-snowflake-call-sits-in-one-module.md) and [0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md), and its vocabulary in the "Training pipeline" section of [`GLOSSARY.md`](../../GLOSSARY.md). This area is built a ticket at a time; these pages describe what is built so far.

- [The pull stage](pull.md): the project's treatment functions, applied in order to the rows its SQL returns.
- [The features stage](features.md): the project's feature functions, applied in order to a table; it never fits anything.
- [The experiment stage](experiment.md): what an experiment does, from its settings to its record.
- [The experiment batch](batch.md): every experiment settings file of a folder run one after another, a failure stopping none, ending with one table.
- [The register stage](register.md): one finished run's exact fitted model registered in the Snowflake Model Registry, with no refit, as a job of its own; the steps to register the demo project's model.
- [Settings](settings.md): every setting of a settings file, what it does and the values it allows, the project settings among them.
- [Running a stage as a Snowflake job](jobs.md): the Snowflake module, the job entry and the submit command; the steps to load the demo csv once and to run the demo project's pull, features stage, experiment and end-to-end run as jobs; a refresh; and what to look for in Snowsight.
- [The comparison table](comparison.md): every run of a project's Snowflake experiment in one table, best first, read from a notebook; how to call it and how to read it.
- [The proving job](proving-job.md): the job that settles, in the owner's Snowflake account, the five facts about Snowflake ML Jobs the pipeline is built on; what to set up, the one command that submits it, and how to read its result.

## Stages

The pipeline has four stages, each run by itself from its own settings file. So far the pull, features and experiment stages are built as stage functions, which run on a DataFrame handed to them, with no Snowflake, and each also runs as a Snowflake job ([Running a stage as a Snowflake job](jobs.md)): the pull runs its SQL and writes its table, the features stage reads a table and writes one, and the experiment reads its table and logs its record to a run of the project's Snowflake experiment. An end-to-end run is one job that runs the pull, the features stage and an experiment in order, stopping at the first failure; it is also how a model is refreshed on newer data.

| Stage | What it does | Built |
| --- | --- | --- |
| Pull | Runs the project's SQL, applies the listed treatment functions, writes a named table. | yes: [the pull stage](pull.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Features | Reads a table, applies the listed feature functions, writes a named table. It never fits anything. | yes: [the features stage](features.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Experiment | Assigns the row sets, fits the treatment steps and one model, evaluates it on the training, validation and test rows, and writes its record. | yes: [the experiment stage](experiment.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Register | Registers the model of one finished experiment in the Snowflake Model Registry. | as a job: [the register stage](register.md) |

## Rules

- **pandas only** ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)): there is no polars version.
- **No module imports Snowflake but the Snowflake module**, `snowflake.py` ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)). The stage functions take resolved settings and DataFrames and write a record to a local folder, so they run and are tested with no connection. A test fails if any other module of the package imports Snowflake. The package's `__init__.py` does not import the Snowflake module either: the job entry and the submit command import it as `from at_ds_toolkit.pipeline import snowflake`.
- **The same rules as the pandas EDA package.** The pipeline reuses the pandas EDA package's private helpers (`src/at_ds_toolkit/eda/pandas_eda/_helpers.py`) for the target rules, the column kinds and the levels, as the modelling package does, so a target and a level mean the same in every area. It calls the helpers, not the public EDA functions, which display their tables.
- **Plain functions.** A settings file is read into a plain dict, its base file resolved by one plain function and the result checked by another; each treatment step is one learn function and one apply function; each algorithm is a small module with a fit function and a predict function, picked by name with a plain `if`/`elif`.
- **Anything learned from data is learned from the training rows only** ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)).
- **Pins move together only when Snowflake upgrades its runtime** ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)). PyYAML, which reads the settings files, and snowflake-ml-python and snowflake-snowpark-python, which the proving job uses, are each pinned to the version runtime 3.1 ships, and so is every package they bring in.

Use the vocabulary in [`GLOSSARY.md`](../../GLOSSARY.md). Keep each function short and plain, with a docstring that says what it does and what it returns (see [`CLAUDE.md`](../../CLAUDE.md)).

## Projects and the demo project

Everything that belongs to one model being built is a project: a folder with the pull's SQL file, one Python file of treatment and feature functions, `functions.py`, the project settings file, `project.yaml`, which names what every stage shares on Snowflake (see [Project settings](settings.md#project-settings)), a settings file each for the pull and the features stage, and a directory of experiment settings files. A setting names a function by its name in `functions.py`. A real project lives in a folder of its own, outside this repo.

The demo project, `projects/customer_churn/`, runs on the customer-churn demo data, `data/customer_churn.csv` (see [the EDA index](../eda/index.md#demo-data)). Its pull treats the demo data with four treatment functions, among them two that drop the rows of the 16 duplicate keys of `customer_id`, which would [stop an experiment](experiment.md#checks-before-fitting). Its features stage adds two features. Its experiment settings files are in `experiments/`. The base file, `base.yaml`, is LightGBM gradient boosting on eleven features, with the `categories` treatment step. Six ablations of it hold only their hypothesis and what differs from the base (see [Base files and overrides](settings.md#base-files-and-overrides)): `drop_income.yaml` drops a feature, `fewer_leaves.yaml` changes one hyperparameter, `tuned.yaml` tunes `num_leaves` and `learning_rate` with 20 trials, `early_stopping.yaml` stops adding trees by the validation rows, `random_forest.yaml` fits a LightGBM random forest, and `calibrated.yaml` calibrates the base's model on the validation rows (see [Calibration](experiment.md#calibration)). `woe.yaml` and `iv.yaml`, whole settings files, are the WoE model and the IV model on the same features, with the `woe` treatment step and the owner's tenure buckets, and `logistic.yaml`, a whole settings file too, is logistic regression on the same features, with the `impute`, `scale` and `one_hot` treatment steps. `scorecard.yaml`, a whole settings file too, is the scorecard on the WoE of `woe.yaml`: 600 points at odds of 50 to 1, and 20 more each time the odds double. Tests read the demo csv in place of the pull's SQL result, run the pull's treatment and the features stage, run the experiments on the result, one at a time and as one [experiment batch](batch.md), and check the records' files. To run one in a notebook, from the repo root:

```python
import pandas as pd
from at_ds_toolkit import pipeline

data_df = pd.read_csv("data/customer_churn.csv", converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
project = "projects/customer_churn"
pulled_df = pipeline.run_pull(pipeline.read_settings(f"{project}/pull.yaml"), data_df, project)
featured_df = pipeline.run_features(pipeline.read_settings(f"{project}/features.yaml"), pulled_df, project)
settings = pipeline.resolve_experiment_settings(f"{project}/experiments/drop_income.yaml")
metrics = pipeline.run_experiment(settings, featured_df, "records/drop_income")
```

## Layout

```
src/at_ds_toolkit/pipeline/             training pipeline package, pandas only
    __init__.py                         imports the public functions, lists them in __all__
    settings.py                         reads a settings file into a dict; resolves an experiment's base; checks the settings of each stage and of the project
    row_sets.py                         assigns each row to the training, validation or test rows by a hash
    checks.py                           the checks before fitting, of the table and of the row sets
    treatment.py                        the treatment steps: a learn and an apply function for each
    algorithms.py                       fits and predicts with the algorithm named, picked by name
    lightgbm_model.py                   the LightGBM algorithm: fit, with early stopping and monotonic directions, predict, and its log lines
    logistic_model.py                   the logistic regression algorithm: check the features, fit, predict, coefficients
    woe_model.py                        the WoE model: fit and predict
    iv_model.py                         the IV model: fit and predict
    scorecard_model.py                  the scorecard: fit, predict, and the points of each level of each feature
    tuning.py                           the plain random search, the tuner outside Snowflake; the plain parts of Snowflake's tuner
    calibration.py                      calibration by sigmoid or isotonic: a fit and an apply function
    evaluation.py                       the long metrics table, and the lift, calibration and importance tables
    plots.py                            the six plots of the record, drawn with no display
    record.py                           writes the files of the record folder; what of it is logged to a run, the run's name, and the statuses a run ends with
    project.py                          looks up a project's functions by name in its functions.py, and applies them
    pull.py                             the pull stage function, run_pull
    features.py                         the features stage function, run_features
    experiment.py                       the experiment stage function, run_experiment
    batch.py                            the experiment batch, run_batch: every settings file of a folder, one at a time
    comparison.py                       the comparison table, comparison_table: a row per run of a Snowflake experiment, best first
    register.py                         the register stage's plain parts: the stops, reading a model back, the sample rows, the code saved
    job_rules.py                        the plain rules of a job the job entry and the submit command share: the stages, the settings files each takes, the overwrite rule, the end-to-end check
    snowflake.py                        the Snowflake module, the only one that imports Snowflake: connect, run SQL, read, write and check a table, tune with Snowflake's tuner, log a record to a run, read the runs and a run's files back, submit a job, register a model

scripts/job_entry.py                    the job entry: the one script a job runs, inside Snowflake
scripts/submit_job.py                   the submit command, run on the owner's machine: submits a stage of a project as a job

projects/customer_churn/                the demo project, on the customer-churn demo data
    pull.sql                            the pull's SQL
    functions.py                        its treatment and feature functions
    project.yaml                        the project settings: what every stage shares on Snowflake
    pull.yaml                           the pull settings
    features.yaml                       the features settings
    register.yaml                       the register settings: the run whose model is registered, and its name and version
    experiments/base.yaml               its base file, a whole experiment
    experiments/drop_income.yaml        an ablation of the base: without income
    experiments/fewer_leaves.yaml       an ablation of the base: smaller trees
    experiments/tuned.yaml              an ablation of the base: tuned
    experiments/early_stopping.yaml     an ablation of the base: early stopping on the validation rows
    experiments/random_forest.yaml      an ablation of the base: a random forest
    experiments/calibrated.yaml         an ablation of the base: calibrated on the validation rows
    experiments/woe.yaml                the WoE model, after the woe step, a whole settings file
    experiments/iv.yaml                 the IV model, after the woe step, a whole settings file
    experiments/logistic.yaml           logistic regression, after impute, scale and one_hot, a whole settings file
    experiments/scorecard.yaml          the scorecard, after the woe step, a whole settings file

tests/pipeline/test_<module>.py         tests, one file per module (test_woe_model.py covers iv_model.py too)
tests/pipeline/test_resolve_settings.py resolving a base file: each merge rule gives the resolved settings expected
tests/pipeline/test_demo_project.py     runs the demo project's pull, features and experiments on the demo csv, the experiments one at a time and as one batch
tests/pipeline/test_lightgbm_model.py   early stopping, monotonic directions and random forest, through the experiment stage
tests/pipeline/test_experiment_tuning.py  tuning, through the experiment stage
tests/pipeline/test_snowflake_tuner.py  the plain parts of Snowflake's tuner: its search space, a trial's rounding, its table of trials, a trial scored in a worker that cannot import the toolkit
tests/pipeline/test_experiment_calibration.py  calibration, through the experiment stage, for every algorithm
tests/pipeline/test_evaluation_tables.py  the lift, calibration and importance tables
tests/pipeline/test_experiment_evaluation.py  the evaluation tables and plots in the record, through the experiment stage
tests/pipeline/test_public_functions.py __all__ lists every public function; only the Snowflake module imports Snowflake
tests/pipeline/test_record.py           what of a record is logged to a run: the flattened settings, their hash, the metrics, the run's name
tests/pipeline/test_comparison.py       the comparison table, built from hand-built runs with no connection, and read from a new Snowflake experiment with stand-ins
tests/test_pipeline_job.py              the job entry and the submit command, with no connection
tests/test_pipeline_table_jobs.py       the pull, features and end-to-end jobs: the overwrite rule, the order, the stop at the first failure
tests/test_pipeline_register_job.py     the register stage as the job entry runs it, with stand-ins for the Snowflake module
tests/data/pipeline_<module>.py         hand-built test data with hand-worked expectations
tests/data/pipeline_runs.py             the tests' shared helpers: run an experiment, read a record's JSON and model back, load a script from its file
tests/data/pipeline_snowflake.py        stand-ins for a session and Snowflake's tracking, so the Snowflake module's logging and reading of runs run with no connection
tests/test_docs.py                      the settings page has an entry for every setting each check accepts

docs/pipeline/index.md                  this page
docs/pipeline/pull.md                   the pull stage
docs/pipeline/features.md               the features stage
docs/pipeline/experiment.md             the experiment stage
docs/pipeline/batch.md                  the experiment batch
docs/pipeline/register.md               the register stage
docs/pipeline/settings.md               every setting of a settings file
docs/pipeline/jobs.md                   running a stage as a Snowflake job, and what to look for in Snowsight
docs/pipeline/comparison.md             the comparison table: how to call it from a notebook and how to read it
docs/pipeline/proving-job.md            the proving job, which settles five facts about Snowflake ML Jobs
```
