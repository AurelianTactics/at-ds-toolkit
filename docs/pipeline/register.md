# The register stage

When a model is agreed, the owner names one finished run of the project's Snowflake experiment, and the register stage registers that run's exact fitted model in the Snowflake Model Registry. Nothing is fitted: the model is read back from the file the run logged, so the registered model is the one that was evaluated, and its metrics are the run's.

The register stage runs only as a Snowflake job, from its own settings file (see [Register settings](settings.md#register-settings)), submitted by itself with the submit command (see [Running a stage as a Snowflake job](jobs.md)). It is never part of an end-to-end run or an experiment batch, so registering is always a deliberate act.

## What it does

The job entry, `scripts/job_entry.py`, inside the job:

1. reads the register settings and checks them (`check_register_settings`), before anything is asked of Snowflake; a folder given in place of the settings file stops it with one line, as the register stage never runs as a batch;
2. reads the run's status, among those of every run of the project's Snowflake experiment (`snowflake.read_run_statuses`, which [the comparison table](comparison.md) uses too): a run that failed, that is not finished, or that the project's Snowflake experiment does not hold stops the stage with one line, such as `The run BASE_20261215_150427 failed, so its model cannot be registered.`; a Snowflake experiment that does not exist yet is created, with no run, so it too stops the stage with one line, `No run BASE_20261215_150427 in the Snowflake experiment CUSTOMER_CHURN.`;
3. reads the run's resolved settings back, `record/settings.yaml` (`snowflake.download_run_file`, as the proving job's fact 4 read a logged file back): a run that fitted a WoE model or an IV model stops the stage with one line, such as `The run WOE_20261215_150427 fitted a WoE model, which cannot be registered in this version.`;
4. reads the run's run facts back, `record/run_facts.yaml` (see [The run facts](experiment.md#the-run-facts)), and builds the model's signature from their `feature_dtypes` (see [The signature](#the-signature)): a run whose run facts hold no dtypes, as every run made before the run facts held them, stops the stage with one line, such as `The run BASE_20261215_150427 recorded no dtypes of its features, which its model's signature is built from: run its experiment again, and register the new run.`;
5. reads back the model, `record/model.pkl`, which for a run that was calibrated is its calibrated model (see [Calibration](experiment.md#calibration)), and the learned treatment values, `record/treatment.json`;
6. registers the model (`snowflake.register_model`) under the settings' `model_name` and `version_name`, in the Model Registry of the project's database and schema, with its signature and no row, and a comment naming the run, and saves with it:
   - under `record/`, the run's `settings.yaml` and `treatment.json`;
   - as its code, the pipeline's code: the toolkit's package, `at_ds_toolkit`, which holds the apply function of every treatment step.

The stage reads no table: every file it reads is the run's own, and no row of data reaches the Model Registry (ADR [0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)).

A model fitted by logistic regression, the scorecard or LightGBM can be registered. The WoE model and the IV model, whose models are their learned tables, cannot in this version.

## The signature

The Model Registry learns the columns a model takes from its signature. The stage builds it by hand, so the registered model holds no row: each experiment records in its run facts, as `feature_dtypes`, the name and dtype of each treated column its model was fitted on, apart from the model file, and the signature gives each of them, in the order fitted, a type:

| The treated column | Its type in the signature |
| --- | --- |
| a category, which the `categories` step makes of text, as LightGBM's text and true/false features | text (`string`) |
| an integer of any width, such as a `one_hot` column, 0 or 1, or LightGBM's `tenure_months` | an integer (`int64`) |
| any other number, such as a scaled feature or a WoE | a decimal (`double`) |

The plain part, `signature_inputs` in `src/at_ds_toolkit/pipeline/register.py`, returns the names and types, as a list of pairs; the Snowflake module (`snowflake.function_signatures`) makes of them a snowflake-ml-python signature for each of the two functions the model is registered with, `predict`, whose output is the class, an integer (`int64`), and `predict_proba`, whose outputs are the chances of the two classes, decimals. The class is always an integer, 0 or 1: the target check lets an experiment's target hold only 0/1 or True/False, and the experiment fits the model on the target as 0/1 integers. These are the names and types snowflake-ml-python itself infers from treated rows and the model's predictions, as it did when the stage handed it 100 treated rows: a test holds them equal for LightGBM and for logistic regression. A logistic or scorecard model was registered before with scikit-learn's other functions too, such as `predict_log_proba` and `decision_function`; it is now registered with these two only.

A run made before the run facts held the dtypes cannot be registered: run its experiment again, and register the new run.

A run recorded before the `one_hot` step named its columns as plain names, such as `plan_basic`, has features named like `plan=basic`, which fail the Model Registry's name check, so the register job fails: run its experiment again, and register the new run.

**A registered model that needs treatment cannot score raw rows by itself in this version.** The registered model takes rows already treated: its learned treatment values and the code that applies them are saved with it, but nothing applies them when the model scores. Every algorithm the stage registers takes a treatment step in the demo project (LightGBM the `categories` step, logistic regression `impute`, `scale` and `one_hot`, the scorecard `woe`), so a row must be treated with `apply_treatment` and the saved `treatment.json` before it is scored. A calibrated run's model is its calibrated model, scikit-learn's `CalibratedClassifierCV` around the frozen fitted model, and it is registered as it is: `log_model` registers a calibrated `LGBMClassifier` (proved by a register job of a calibrated run on 2026-12-17), so the registered model scores calibrated chances and nothing is applied after it. That its scores equal those of the record's `model.pkl` was not compared (see [What the owner proves by running it](#what-the-owner-proves-by-running-it)). Calibration is inside the registered model; treatment is not, and a wrapper that treats raw rows inside the registered model is on the backlog.

## Register the demo project's model

Set up once, as for the experiment job (see [Run the demo project as jobs](jobs.md#run-the-demo-project-as-jobs)). The role also needs CREATE MODEL on the schema, which the setup wizard does not grant; in Snowsight, with the names the wizard offers:

```sql
USE ROLE ACCOUNTADMIN;
GRANT CREATE MODEL ON SCHEMA AT_DS_TOOLKIT.PIPELINE TO ROLE AT_DS_TOOLKIT_ROLE;
```

Give your own database, schema and role if you named them otherwise. In an enterprise account, where a tech team sets up the role, CREATE MODEL is among the grants on [the grants handover](grants.md).

1. **Run an experiment as a job**, such as the base file, as [the experiment job's steps](jobs.md#run-the-demo-project-as-jobs) say:

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn experiment experiments/base.yaml --connection at_ds_toolkit
   ```

   Its log ends `Logged the record to the run BASE_... of the Snowflake experiment CUSTOMER_CHURN, finished.` Note the run's name; Snowsight shows it too, in the Snowflake experiment `CUSTOMER_CHURN`.

2. **Name the run in the register settings.** In `projects/customer_churn/register.yaml`, replace the run's name, the owner's own `TUNED_20261216_185125`, by the one you noted. Leave `model_name: CUSTOMER_CHURN` and `version_name: V1`, or give your own; a second registration of the same model needs a new `version_name`, such as `V2`.

3. **Submit the register stage.** From the repo root:

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn register register.yaml --connection at_ds_toolkit
   ```

   The command prints the run it reads, that it reads no table, and the model it registers, and waits: type the model's name, `CUSTOMER_CHURN`, and press Enter (see [The approval prompt](jobs.md#the-approval-prompt)). It then prints the job's id, waits, prints the job's log, with a line for each file read back from the run and `Registered the model as version V1 of CUSTOMER_CHURN in the Snowflake Model Registry.`, and ends with `Job ... ended with status DONE.` The job is named `PIPELINE_REGISTER`, to which Snowflake adds a unique suffix.

4. **Look in Snowsight.** Under AI & ML, Models, in the project's database and schema: the model `CUSTOMER_CHURN`, its version `V1`, and the comment naming the run.

To see a stop, name a failed run in `register.yaml`, such as the `TYPO_...` run of [the failed experiment](jobs.md#what-to-look-for-in-snowsight), and submit again: the job ends failed, and its log ends `ValueError: The run TYPO_... failed, so its model cannot be registered.`

To score rows with the registered model, from a notebook, treat them first, as the run's `treatment.json` says:

```python
import json
from snowflake.ml.registry import Registry
from at_ds_toolkit.pipeline.treatment import apply_treatment

version = Registry(session).get_model("CUSTOMER_CHURN").version("V1")
learned_steps = json.load(open("treatment.json"))  # the run's record/treatment.json, downloaded from Snowsight
scores = version.run(apply_treatment(featured_df[features], learned_steps), function_name="predict_proba")
```

`features` is the run's `features` setting, and `featured_df` rows of the table it read.

## Removing what the stage creates

In the project's database and schema:

```sql
DROP MODEL CUSTOMER_CHURN;            -- the model, with every version registered under it
SHOW SERVICES LIKE 'PIPELINE_%';      -- the jobs, PIPELINE_REGISTER_...
DROP SERVICE PIPELINE_REGISTER_...;   -- each job by the name shown, which ends with a suffix Snowflake added
```

## What the owner proves by running it

The proving job proved reading a logged file back from a run (fact 4), and the stage reads each file back the same way. These calls were not proved by it, and the steps above prove them. Each is written as snowflake-ml-python 2.10.0's own source makes it:

- That a run's status reads back from `SHOW RUNS IN EXPERIMENT` (`snowflake.read_run_statuses`, as for the comparison table), its name in upper case, as `FINISHED` for a finished run and `FAILED` for a failed one, the values of snowflake-ml-python's `RunStatus`.
- That `Registry(session).log_model` registers, from inside a job, a LightGBM `LGBMClassifier` and scikit-learn's `LogisticRegression` read back from their pickle, with the signature the stage builds and no rows (see [The signature](#the-signature)), a LightGBM model's categorical columns given as text. Before, they were registered with 100 treated sample rows, and so were the jobs below; a register job with the signature and no rows has not yet been run. A calibrated run's `CalibratedClassifierCV` around a frozen `LGBMClassifier` registers too: a register job of the `calibrated.yaml` experiment's run ended DONE on 2026-12-17. A calibrated logistic run has not been registered.
- That every feature of the signature is a name the registry takes. The first register job, of a logistic run, showed one was not: the registry takes a feature only by a plain Snowflake name, read in upper case, and the `one_hot` step named its columns as `plan=basic`, so the job failed with `Your feature plan=basic cannot be resolved as valid SQL identifier`. The step now names them as plain names, as `plan_basic` (see [the treatment steps](experiment.md)), so only a run made since can be registered when it has a `one_hot` step. The next register job, of a LightGBM run, failed with `Unsupported type confronted in True`: the registry takes a category column only when its categories are text, and the `categories` step made a boolean feature a category of `True` and `False`. The step now makes every category its text, so only a LightGBM run made since can be registered. Both were caught on Snowflake, then checked before the next job with snowflake-ml-python's model packager, which infers the signature from the sample rows and scores them as `log_model` does, on the owner's machine: every demo experiment that can be registered packaged.
- That `user_files` saves the record's files with the model under `record/`, and `code_paths` saves the toolkit as its code: inside a job the toolkit is imported from a zip file, which the stage extracts into a folder first.
- That the role needs CREATE MODEL on the schema and nothing more, and that no warehouse is needed to register from a job.
- That `version.run(..., function_name="predict_proba")` scores treated rows with the scores the run's record gives. Given no rows, `log_model` scores nothing when it registers, so this is the first time the registered model scores: for every algorithm, and for a calibrated run, compare its scores with those of the record's `model.pkl` on the same treated rows.
- That a registered model holds no row: in Snowsight, the model version's files hold the model, `record/settings.yaml`, `record/treatment.json` and the toolkit's code, and no sample of the table.
