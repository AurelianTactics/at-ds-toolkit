# The register stage

When a model is agreed, the owner names one finished run of the project's Snowflake experiment, and the register stage registers that run's exact fitted model in the Snowflake Model Registry. Nothing is fitted: the model is read back from the file the run logged, so the registered model is the one that was evaluated, and its metrics are the run's.

The register stage runs only as a Snowflake job, from its own settings file (see [Register settings](settings.md#register-settings)), submitted by itself with the submit command (see [Running a stage as a Snowflake job](jobs.md)). It is never part of an end-to-end run or an experiment batch, so registering is always a deliberate act.

## What it does

The job entry, `scripts/job_entry.py`, inside the job:

1. reads the register settings and checks them (`check_register_settings`), before anything is asked of Snowflake; a folder given in place of the settings file stops it with one line, as the register stage never runs as a batch;
2. reads the run's status, among those of every run of the project's Snowflake experiment (`snowflake.read_run_statuses`, which [the comparison table](comparison.md) uses too): a run that failed, that is not finished, or that the project's Snowflake experiment does not hold stops the stage with one line, such as `The run BASE_20261215_150427 failed, so its model cannot be registered.`; a Snowflake experiment that does not exist yet is created, with no run, so it too stops the stage with one line, `No run BASE_20261215_150427 in the Snowflake experiment CUSTOMER_CHURN.`;
3. reads the run's resolved settings back, `record/settings.yaml` (`snowflake.download_run_file`, as the proving job's fact 4 read a logged file back): a run that fitted a WoE model or an IV model stops the stage with one line, such as `The run WOE_20261215_150427 fitted a WoE model, which cannot be registered in this version.`;
4. reads back the model, `record/model.pkl`, which for a run that was calibrated is its calibrated model (see [Calibration](experiment.md#calibration)), and the learned treatment values, `record/treatment.json`;
5. reads the table the run read and treats its first 100 rows as the model saw its rows, so the Model Registry learns the columns and dtypes the model takes;
6. registers the model (`snowflake.register_model`) under the settings' `model_name` and `version_name`, in the Model Registry of the project's database and schema, with a comment naming the run, and saves with it:
   - under `record/`, the run's `settings.yaml` and `treatment.json`;
   - as its code, the pipeline's code: the toolkit's package, `at_ds_toolkit`, which holds the apply function of every treatment step.

A model fitted by logistic regression, the scorecard or LightGBM can be registered. The WoE model and the IV model, whose models are their learned tables, cannot in this version.

A run recorded before the `one_hot` step named its columns as plain names, such as `plan_basic`, has features named like `plan=basic`, which fail the Model Registry's name check, so the register job fails: run its experiment again, and register the new run.

**A registered model that needs treatment cannot score raw rows by itself in this version.** The registered model takes rows already treated: its learned treatment values and the code that applies them are saved with it, but nothing applies them when the model scores. Every algorithm the stage registers takes a treatment step in the demo project (LightGBM the `categories` step, logistic regression `impute`, `scale` and `one_hot`, the scorecard `woe`), so a row must be treated with `apply_treatment` and the saved `treatment.json` before it is scored. A calibrated run's model is its calibrated model, scikit-learn's `CalibratedClassifierCV` around the frozen fitted model, and it is registered as it is: `log_model` registers a calibrated `LGBMClassifier` (proved by a register job of a calibrated run on 2026-12-17), so the registered model scores calibrated chances and nothing is applied after it. That its scores equal those of the record's `model.pkl` was not compared (see [What the owner proves by running it](#what-the-owner-proves-by-running-it)). Calibration is inside the registered model; treatment is not, and a wrapper that treats raw rows inside the registered model is on the backlog.

## Register the demo project's model

Set up once, as for the experiment job (see [Run the demo project as jobs](jobs.md#run-the-demo-project-as-jobs)). The role also needs CREATE MODEL on the schema, which the setup wizard does not grant; in Snowsight, with the names the wizard offers:

```sql
USE ROLE ACCOUNTADMIN;
GRANT CREATE MODEL ON SCHEMA AT_DS_TOOLKIT.PIPELINE TO ROLE AT_DS_TOOLKIT_ROLE;
```

Give your own database, schema and role if you named them otherwise.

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

   The command prints the table the run read, named in full from the run's settings, and the model it registers, and waits: type the model's name, `CUSTOMER_CHURN`, and press Enter (see [The approval prompt](jobs.md#the-approval-prompt)). It then prints the job's id, waits, prints the job's log, with a line for each file read back from the run and `Registered the model as version V1 of CUSTOMER_CHURN in the Snowflake Model Registry.`, and ends with `Job ... ended with status DONE.` The job is named `PIPELINE_REGISTER`, to which Snowflake adds a unique suffix.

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
- That `Registry(session).log_model` registers, from inside a job, a LightGBM `LGBMClassifier` and scikit-learn's `LogisticRegression` read back from their pickle, with the treated sample rows for their signature, a LightGBM model's categorical columns among them. A calibrated run's `CalibratedClassifierCV` around a frozen `LGBMClassifier` registers too: a register job of the `calibrated.yaml` experiment's run ended DONE on 2026-12-17. A calibrated logistic run has not been registered.
- That every feature of the treated sample rows is a name the registry takes. The first register job, of a logistic run, showed one was not: the registry takes a feature only by a plain Snowflake name, read in upper case, and the `one_hot` step named its columns as `plan=basic`, so the job failed with `Your feature plan=basic cannot be resolved as valid SQL identifier`. The step now names them as plain names, as `plan_basic` (see [the treatment steps](experiment.md)), so only a run made since can be registered when it has a `one_hot` step. The next register job, of a LightGBM run, failed with `Unsupported type confronted in True`: the registry takes a category column only when its categories are text, and the `categories` step made a boolean feature a category of `True` and `False`. The step now makes every category its text, so only a LightGBM run made since can be registered. Both were caught on Snowflake, then checked before the next job with snowflake-ml-python's model packager, which infers the signature from the sample rows and scores them as `log_model` does, on the owner's machine: every demo experiment that can be registered packaged.
- That `user_files` saves the record's files with the model under `record/`, and `code_paths` saves the toolkit as its code: inside a job the toolkit is imported from a zip file, which the stage extracts into a folder first.
- That the role needs CREATE MODEL on the schema and nothing more, and that no warehouse is needed to register from a job.
- That `version.run(..., function_name="predict_proba")` scores treated rows with the scores the run's record gives. For a calibrated run this has not been compared: `log_model` scores the sample rows to infer the signature, so the registered calibrated model scores without error, but its scores were not checked against the record's `model.pkl` on the same treated rows.
