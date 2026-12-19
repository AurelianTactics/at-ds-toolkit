# Training pipeline

The training pipeline turns a table into a model to keep: it fits and evaluates models against a binary target, one experiment at a time, and writes a record of each. It is one pandas-only package:

- `at_ds_toolkit.pipeline` for pandas DataFrames

The whole design is spec #133 (a GitHub issue), with its decisions in ADRs [0004](../adr/0004-rows-are-assigned-to-row-sets-by-a-hash.md), [0005](../adr/0005-every-snowflake-call-sits-in-one-module.md) and [0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md), and its vocabulary in the "Training pipeline" section of [`GLOSSARY.md`](../../GLOSSARY.md). These pages describe its first version: the four stages, the experiment batch, the end-to-end run and the comparison table. What the first version left out is on the backlog in [`to_do.md`](../../to_do.md).

- [The pull stage](pull.md): the project's treatment functions, applied in order to the rows its SQL returns; the SQL rule, which holds the SQL to one select.
- [The features stage](features.md): the project's feature functions, applied in order to a table; it never fits anything.
- [The experiment stage](experiment.md): what an experiment does, from its settings to its record.
- [The experiment batch](batch.md): every experiment settings file of a folder run one after another, a failure stopping none, ending with one table.
- [The register stage](register.md): one finished run's exact fitted model registered in the Snowflake Model Registry, with no refit, as a job of its own; the steps to register the demo project's model.
- [Settings](settings.md): every setting of a settings file, what it does and the values it allows, the project settings among them.
- [Running a stage as a Snowflake job](jobs.md): the Snowflake module, the job entry and the submit command; the job rules, and `check_project`, which runs them on a project folder with no connection; `keep_rows`, which keeps the pull's and the features stage's tables as transient tables, writes them as temporary tables, gone when the job ends, or writes none and passes the rows between stages in the job's memory; the approval prompt, where the user types a name before a job that writes a kept table or registers a model; the steps to load the demo csv once and to run the demo project's pull, features stage, experiment and end-to-end run as jobs; an experiment batch as one job, run again with `--skip-finished`; the tuned experiment with Snowflake's tuner; a refresh; and what to look for in Snowsight.
- [The metrics, and where to find them](metrics.md): each metric and each file of the record that holds metrics, what a good or bad value looks like and where it is found; the one command that runs an experiment as a job, and how to read the results back.
- [The comparison table](comparison.md): every run of a project's Snowflake experiment in one table, best first, read from a notebook; how to call it and how to read it.
- [The toolkit as a copy in another repo](copy-in-another-repo.md): what to do after dragging the toolkit's zip into another repo, which may have no hook and no CI: the files written by hand, the connection file among them, the job-rule tests to run after each copy and after any edit to a rule file, and the pre-commit hook; what holds whatever the agent does; the steps, not yet tried, that make GitHub Copilot ask before a submit command and before an edit to a rule file, and its instructions file.
- [The role's grants: the handover to the tech team](grants.md): the SQL script a tech team runs to create the role the pipeline runs as, read only on the named source tables and creating in one schema of the data science database; what the role is for and why its grants are the barrier, what it must never be given, how to add a source table or a second source environment, the extras the user may ask for, and the audit query of what the role read and wrote.
- [The proving job](proving-job.md): the job that settled, in the owner's Snowflake account, the five facts about Snowflake ML Jobs the pipeline is built on; the setup wizard, what to set up, the one command that submits it, and how to read its result.

## Stages

The pipeline has four stages, each run by itself from its own settings file. The pull, features and experiment stages are stage functions, which run on a DataFrame handed to them, with no Snowflake, and each also runs as a Snowflake job ([Running a stage as a Snowflake job](jobs.md)): the pull runs its SQL and writes its table, the features stage reads a table and writes one, and the experiment reads its table and logs its record to a run of the project's Snowflake experiment. The register stage runs only as a job. An end-to-end run is one job that runs the pull, the features stage and an experiment in order, stopping at the first failure; it is also how a model is refreshed on newer data.

| Stage | What it does | Described in |
| --- | --- | --- |
| Pull | Runs the project's SQL, applies the listed treatment functions, writes a named table. | [the pull stage](pull.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Features | Reads a table, applies the listed feature functions, writes a named table. It never fits anything. | [the features stage](features.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Experiment | Assigns the row sets, fits the treatment steps and one model, evaluates it on the training, validation and test rows, and writes its record. | [the experiment stage](experiment.md), and as a job: [Running a stage as a Snowflake job](jobs.md) |
| Register | Registers the model of one finished experiment in the Snowflake Model Registry. | as a job only: [the register stage](register.md) |

## Rules

- **pandas only** ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)): there is no polars version.
- **No module imports Snowflake but the Snowflake module**, `snowflake.py` ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)). The stage functions take resolved settings and DataFrames and write a record to a local folder, so they run and are tested with no connection. A test fails if any other module of the package imports Snowflake. The package's `__init__.py` does not import the Snowflake module either: the job entry and the submit command import it as `from at_ds_toolkit.pipeline import snowflake`.
- **The same rules as the pandas EDA package.** The pipeline reuses the pandas EDA package's private helpers (`src/at_ds_toolkit/eda/pandas_eda/_helpers.py`) for the target rules, the column kinds and the levels, as the modelling package does, so a target and a level mean the same in every area. It calls the helpers, not the public EDA functions, which display their tables.
- **Plain functions.** A settings file is read into a plain dict, its base file resolved by one plain function, the result checked by another and its defaults filled by a third; each treatment step is one learn function and one apply function; each algorithm is a small module with a fit function and a predict function, picked by name with a plain `if`/`elif`.
- **Anything learned from data is learned from the training rows only** ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)).
- **Pins move together only when Snowflake upgrades its runtime** ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)). PyYAML, which reads the settings files, and snowflake-ml-python and snowflake-snowpark-python, which the proving job uses, are each pinned to the version runtime 3.1 ships, and so is every package they bring in.

- **Every setting is checked before anything runs**, and each has an entry on the [settings page](settings.md) that says what it does, whether it is required, and its default. A test fails if a setting the check accepts has no entry, or an entry does not say whether it is required.
- **Job rules run before every job** ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). The role's grants are the barrier; the job rules are a second line. One function, `project_faults` in `job_rules.py`, runs every job rule on a project folder with no connection, and returns each fault as one line. The submit command runs it before it connects, the job entry before it reads or writes, and the user can run it alone with `check_project` (see [Job rules](jobs.md#job-rules)). A new job rule is added to that one function.
- **No password or key in a settings file**: the connection comes from the owner's own Snowflake connection file, so a project can be committed safely.

Use the vocabulary in [`GLOSSARY.md`](../../GLOSSARY.md). Keep each function short and plain, with a docstring that says what it does and what it returns (see [`CLAUDE.md`](../../CLAUDE.md)).

## Adding to the pipeline

- **A setting:** add it to its stage's dict of known settings in `settings.py`, with whether it must be given, and check its value in that stage's check function; an optional experiment setting with a default value gets it in `settings.py` too, filled by `fill_experiment_defaults`, and is read plainly wherever it is used ([ADR 0007](../adr/0007-resolved-settings-hold-every-default.md)); add its entry to the [settings page](settings.md), under its stage's heading, starting with `Required` or with `Optional` and what is used when it is not given. A test fails if either is missing.
- **A treatment step:** write its learn and apply functions in `treatment.py`, the learn function returning a plain dict that can be written as JSON, learned from the training rows only; add its name to `TREATMENT_STEPS` in `settings.py`, and its own settings, if any, to `TREATMENT_STEP_SETTINGS` and their defaults to `TREATMENT_STEP_DEFAULTS`; test that its learned values do not change when only the validation and test rows change; and add it to [the treatment steps](experiment.md#treatment-steps).
- **An algorithm:** write a small module with a `fit` and a `predict` function, pick it by name in each `if`/`elif` of `algorithms.py`, add its name to `ALGORITHMS` in `settings.py`, add an experiment of it to the demo project's `experiments/` folder (a test fails if an algorithm has none), and add it to [the algorithms](experiment.md#algorithms).
- **A Snowflake call:** write it as a plain function in `snowflake.py`, the only module that imports Snowflake, and list what the owner must prove by running it under the page of the stage that uses it, as CI cannot run it.

## Projects and the demo project

Everything that belongs to one model being built is a project: a folder with the pull's SQL file, one Python file of treatment and feature functions, `functions.py`, the project settings file, `project.yaml`, which names what every stage shares on Snowflake (see [Project settings](settings.md#project-settings)), a settings file each for the pull, the features stage and the register stage, and a directory of experiment settings files. A setting names a function by its name in `functions.py`. A real project lives in a folder of its own, outside this repo; the [submit command](jobs.md) takes the path of its folder.

```
my_project/                             a project, in a folder of its own
    pull.sql                            the pull's SQL, plain SQL that can be run by hand
    functions.py                        the treatment and feature functions: each takes a DataFrame and returns one
    project.yaml                        the project settings: the database and schema, compute pool, Snowflake stage,
                                          runtime and Snowflake experiment every stage shares
    pull.yaml                           the pull settings: the SQL file, the treatment functions, the table written
    features.yaml                       the features settings: the table read, the feature functions, the table written
    register.yaml                       the register settings: the run whose model is registered, its name and version
    experiments/                        the experiment settings files, one per experiment, run as one batch
        base.yaml                         a whole experiment, which the ablations name as their base
        <ablation>.yaml                   its hypothesis and only the settings that differ from the base
```

The demo project, `projects/customer_churn/`, runs on the customer-churn demo data, `data/customer_churn.csv` (see [the EDA index](../eda/index.md#demo-data)). Its pull treats the demo data with four treatment functions, among them two that drop the rows of the 16 duplicate keys of `customer_id`, which would [stop an experiment](experiment.md#checks-before-fitting). Its features stage adds two features. Its experiment settings files are in `experiments/`. The base file, `base.yaml`, is LightGBM gradient boosting on eleven features, with the `categories` treatment step. Six ablations of it hold only their hypothesis and what differs from the base (see [Base files and overrides](settings.md#base-files-and-overrides)): `drop_income.yaml` drops a feature, `fewer_leaves.yaml` changes one hyperparameter, `tuned.yaml` tunes `num_leaves` and `learning_rate` with 20 trials of Snowflake's Bayesian search, so it runs only as a job (give `search: random` to run it in a notebook), `early_stopping.yaml` stops adding trees by the validation rows, `random_forest.yaml` fits a LightGBM random forest, and `calibrated.yaml` calibrates the base's model on the validation rows (see [Calibration](experiment.md#calibration)). `woe.yaml` and `iv.yaml`, whole settings files, are the WoE model and the IV model on the same features, with the `woe` treatment step and the owner's tenure buckets, and `logistic.yaml`, a whole settings file too, is logistic regression on the same features, with the `impute`, `scale` and `one_hot` treatment steps. `scorecard.yaml`, a whole settings file too, is the scorecard on the WoE of `woe.yaml`: 600 points at odds of 50 to 1, and 20 more each time the odds double. Tests read the demo csv in place of the pull's SQL result, run the pull's treatment and the features stage, run the experiments on the result, one at a time and as one [experiment batch](batch.md), in which only `tuned.yaml` fails, as it asks for Snowflake's tuner, and check the records' files. A test fails if the demo project has no experiment of an algorithm, or none of LightGBM's gradient boosting or random forest. To run one in a notebook, from the repo root:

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

The record is written to `records/drop_income/`, which git ignores.

## Layout

```
src/at_ds_toolkit/pipeline/             training pipeline package, pandas only
    __init__.py                         imports the public functions, lists them in __all__
    settings.py                         reads a settings file into a dict; resolves an experiment's settings (its base, the check, every default); checks the settings of each stage and of the project
    row_sets.py                         assigns each row to the training, validation or test rows by a hash
    checks.py                           the checks before fitting, of the table and of the row sets
    treatment.py                        the treatment steps: a learn and an apply function for each
    algorithms.py                       fits and predicts with the algorithm named, picked by name
    lightgbm_model.py                   the LightGBM algorithm: fit, with early stopping and monotonic directions, predict, its log lines, and its built-in importance
    logistic_model.py                   the logistic regression algorithm: check the features, fit, predict, coefficients
    woe_model.py                        the WoE model: fit and predict
    iv_model.py                         the IV model: fit and predict
    scorecard_model.py                  the scorecard: fit, predict, and the points of each level of each feature
    tuning.py                           the plain random search, the tuner outside Snowflake; the plain parts of Snowflake's tuner
    calibration.py                      calibration by sigmoid or isotonic: scikit-learn's CalibratedClassifierCV around the frozen fitted model, and its base model
    evaluation.py                       each metric's name and direction, the long metrics table, and the lift, top shares, confusion matrix, calibration and importance tables
    evaluation_record.py                writes the evaluation part of a record, write_evaluation: the metrics table, the evaluation tables and plots, LightGBM's built-in importance, the evaluation's log lines; each output fails alone, and the list of failures lives only here
    plots.py                            the plots of the record, and LightGBM's built-in importance plot, drawn with no display
    record.py                           writes the files of the record folder; what of it is logged to a run, the run's name, and the statuses a run ends with
    project.py                          looks up a project's functions by name in its functions.py, and applies them
    pull.py                             the pull stage function, run_pull
    features.py                         the features stage function, run_features
    experiment.py                       the experiment stage function, run_experiment
    batch.py                            the experiment batch, run_batch: every settings file of a folder, one at a time
    comparison.py                       the comparison table, comparison_table: a row per run of a Snowflake experiment, best first
    table_list.py                       the lines of the list_tables command, from the schema's tables and the runs' settings
    register.py                         the register stage's plain parts: the stops, reading a model back, the model's signature, the code saved
    job_rules.py                        the plain rules of a job the job entry and the submit command share: the stages, the settings files each takes, the table stamp and whether a table may be written, the end-to-end check, the SQL rule, project_faults, every job rule on a project folder, and the grant check, a role's grants read against what a project needs
    snowflake.py                        the Snowflake module, the only one that imports Snowflake: connect, check a session, run SQL, read, write and check a table, tune with Snowflake's tuner, log a record to a run, read the runs and a run's files back, read the role's grants, submit a job, register a model

scripts/job_entry.py                    the job entry: the one script a job runs, inside Snowflake
scripts/submit_job.py                   the submit command, run on the owner's machine: submits a stage of a project as a job
scripts/check_project.py                the check_project command: runs every job rule on a project folder, with no
                                          connection, and prints each fault the user must fix
scripts/list_tables.py                  the list_tables command: lists the tables of a project's schema the pipeline
                                          wrote, and prints the statements that would drop them; changes nothing
scripts/check_grants.py                 the check_grants command: prints each grant the project needs that the role
                                          lacks and each grant beyond the list; changes nothing
scripts/setup_snowflake.sh              the setup wizard: walks the owner through the Snowflake objects the jobs need,
                                          for a personal account and the demo
scripts/snowflake_role_grants.sql       the grants of the role the pipeline runs as, for a tech team to run: read only on
                                          the named source tables, writes in one schema of the data science database;
                                          its page is grants.md
scripts/submit_proving_job.py           submits the proving job
scripts/proving_job/proving_job.py      the proving job, which settles five facts about Snowflake ML Jobs
scripts/proving_job/stub_project/       the stub project the proving job imports: functions.py and pull.sql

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
    experiments/tuned.yaml              an ablation of the base: tuned by Snowflake's Bayesian search, so run as a job
    experiments/early_stopping.yaml     an ablation of the base: early stopping on the validation rows
    experiments/random_forest.yaml      an ablation of the base: a random forest
    experiments/calibrated.yaml         the calibrated twin of the base: calibrated on the validation rows
    experiments/woe.yaml                the WoE model, after the woe step, a whole settings file
    experiments/iv.yaml                 the IV model, after the woe step, a whole settings file
    experiments/logistic.yaml           logistic regression, after impute, scale and one_hot, a whole settings file
    experiments/scorecard.yaml          the scorecard, after the woe step, a whole settings file

tests/pipeline/test_<module>.py         tests, one file per module (test_woe_model.py covers iv_model.py too), but for
                                          algorithms.py, logistic_model.py and project.py, tested through the
                                          experiment, scorecard, pull and features tests
tests/pipeline/test_experiment_scorecard.py  the scorecard's coefficients and points, through the experiment stage
tests/pipeline/test_resolve_settings.py resolving a base file: each merge rule gives the resolved settings expected; a
                                          failed check raises from it, and every default is filled after the check
tests/pipeline/test_demo_project.py     runs the demo project's pull, features and experiments on the demo csv, the experiments one at a time and as one batch; it has an experiment for each algorithm
tests/pipeline/test_lightgbm_model.py   early stopping, monotonic directions and random forest, through the experiment stage
tests/pipeline/test_lightgbm_importance.py  LightGBM's built-in importance: SHAP values that add up to the log odds, the table and plot in the record
tests/pipeline/test_experiment_tuning.py  tuning, through the experiment stage
tests/pipeline/test_snowflake_tuner.py  the plain parts of Snowflake's tuner: its search space, a trial's rounding, its table of trials, a trial scored in a worker that cannot import the toolkit
tests/pipeline/test_experiment_calibration.py  calibration, through the experiment stage, for each algorithm that can be calibrated
tests/pipeline/test_evaluation_tables.py  the lift, calibration and importance tables
tests/pipeline/test_top_shares.py       the top shares table, the confusion matrix, and the lift and capture rate of each top share in the metrics table
tests/pipeline/test_experiment_evaluation.py  the evaluation tables and plots in the record, through the experiment stage
tests/pipeline/test_evaluation_record.py  write_evaluation, called directly on the hand-built scored rows: the files and
                                          log lines it writes; a metric, table or plot that fails is left out and
                                          logged, a plot of a failed table skipped, the failures grouped in the log
                                          and written to failed_outputs.txt, and an interrupt still stops it
tests/pipeline/test_experiment_failed_outputs.py  a failed metrics table leaves a whole experiment, and a batch, running to
                                          its end; a fault in the settings, a check before fitting and an error in
                                          fitting still stop an experiment
tests/pipeline/test_public_functions.py __all__ lists every public function; only the Snowflake module imports Snowflake
tests/pipeline/test_record.py           what of a record is logged to a run: the flattened settings, their hash, the metrics, the run's name
tests/pipeline/test_comparison.py       the comparison table, built from hand-built runs with no connection, and read from a new Snowflake experiment with stand-ins
tests/pipeline/test_snowflake_session.py  the session check in connect and job_session, and the table calls naming their database and schema, against the stand-in session
tests/test_pipeline_job.py              the job entry and the submit command, with no connection
tests/test_pipeline_table_jobs.py       the pull, features and end-to-end jobs: the table stamp and whether a table may be written, the order, the stop at the first failure
tests/test_check_project.py             the check_project command's lines; a faulty project stops the submit command and
                                          the job entry before the Snowflake module's stand-ins are called
tests/test_pipeline_register_job.py     the register stage as the job entry runs it, with stand-ins for the Snowflake module
tests/test_list_tables.py               the list_tables command against the stand-in session: its lines, and that it
                                          sends only statements that read
tests/pipeline/test_grant_check.py      the grant check on hand-built grant rows: each grant missing and each kind of
                                          grant beyond the list gives its line; what the demo project needs
tests/test_check_grants.py              the check_grants command against the stand-in session: its lines, how it ends,
                                          and that it sends only statements that read
tests/test_proving_job.py               the proving job and its submit command, with no connection
tests/data/pipeline_<module>.py         hand-built test data with hand-worked expectations
tests/data/pipeline_runs.py             the tests' shared helpers: run an experiment, read a record's JSON and model back, load a script from its file
tests/data/pipeline_snowflake.py        stand-ins for a session, which records each statement sent, and Snowflake's tracking, so the Snowflake module's session check, table calls, logging and reading of runs run with no connection
tests/test_docs.py                      the settings page has an entry for every setting each check accepts, each
                                          starting with whether it is required, and its default when it is not;
                                          every pipeline page's links lead to files
tests/test_grants_page.py               the grants handover: the index and the jobs, register and proving-job pages
                                          point to it, its links lead to files, its list of what the role must never be
                                          given is the script's; the script sets each name once and creates only the role
tests/test_copy_page.py                 the page for the toolkit as a copy in another repo: the index lists it, its links
                                          lead to files, and it and the Copilot instructions file name the rule files
                                          and the test files they should

.github/copilot-instructions.md         the instructions file for GitHub Copilot, for the toolkit as a copy in another repo

docs/pipeline/index.md                  this page
docs/pipeline/pull.md                   the pull stage
docs/pipeline/features.md               the features stage
docs/pipeline/experiment.md             the experiment stage
docs/pipeline/batch.md                  the experiment batch
docs/pipeline/register.md               the register stage
docs/pipeline/settings.md               every setting of a settings file
docs/pipeline/jobs.md                   running a stage as a Snowflake job, and what to look for in Snowsight
docs/pipeline/metrics.md                the metrics and the files that hold them: what each is, good or bad, and where
docs/pipeline/comparison.md             the comparison table: how to call it from a notebook and how to read it
docs/pipeline/proving-job.md            the proving job, which settles five facts about Snowflake ML Jobs
docs/pipeline/grants.md                 the role's grants: the handover to the tech team, its extras and the audit query
docs/pipeline/copy-in-another-repo.md   the toolkit as a copy in another repo, and the steps for GitHub Copilot
```
