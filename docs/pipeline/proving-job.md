# The proving job

The training pipeline is built for Snowflake first ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)), on five facts about Snowflake ML Jobs that no Snowflake doc confirmed. The proving job settled them in the owner's account before any pipeline code was written against them, and all five passed. Run it again to check a new account or a new runtime: if a fact fails, ADR 0005 changes first.

1. A job submitted from a directory, with its runtime named, can import both the toolkit and a project folder.
2. Code in a job writes a DataFrame back as a table and reads a table into a pandas DataFrame.
3. Code in a job logs settings, metrics and a folder of files to a run of a Snowflake experiment.
4. A later job reads one of those logged files back.
5. Snowflake's tuner runs inside a job, with its random search and with its Bayesian search.

The proving job sits outside the toolkit's packages, and no module of the toolkit imports it. CI has no Snowflake connection: its tests (`tests/test_proving_job.py`) run only the parts that need none.

## What is in it

```
scripts/setup_snowflake.sh                 a wizard, run once on the owner's machine: sets up everything "What to set up" lists
scripts/submit_proving_job.py              the one command, run on the owner's machine: submits the two jobs and prints their logs
scripts/proving_job/                       the folder submitted as each job
scripts/proving_job/proving_job.py         the script each job runs: checks the facts, one line each
scripts/proving_job/stub_project/          a stub project folder: one Python file and one SQL file
```

The submit command submits `scripts/proving_job/` twice, as two jobs one after the other. Each job names its runtime, 3.1, and the toolkit is uploaded with it as an import (`imports=[at_ds_toolkit]`), which Snowflake zips and puts on the job's import path. The stub project is a folder of the submitted directory, which Snowflake uploads file by file and puts on the import path.

- **The first job** checks facts 1, 2, 3 and 5, and logs a run named `PROVING_JOB_RUN_<start time>`.
- **The second job**, submitted when the first has ended, checks fact 4: it reads a file of that run back.

## What to set up

The wizard `scripts/setup_snowflake.sh` walks through all four, from a bash shell at the repo root (Git Bash on Windows): `bash scripts/setup_snowflake.sh`. It is written for a personal account and the demo: it makes the database, the warehouse and the compute pool itself, as ACCOUNTADMIN. In an enterprise account, where a tech team sets up the pipeline's role, use [the grants handover](grants.md) in its place: one script that creates the role and grants it read-only access to the source tables and the right to create in one schema of the data science database.
- **What it makes on your machine:** a key-pair sign-in, with the private key kept in `~/.snowflake/keys/`.
- **What it makes in Snowflake:** one SQL script, which you run in Snowsight as ACCOUNTADMIN. It creates a dedicated role, an XSMALL warehouse, the database and schema, and a one-node `CPU_X64_S` compute pool, and grants the role the privileges below.
- **The connection:** it writes the connection into `~/.snowflake/connections.toml`, then signs in with it and checks every grant.
- **Where your answers go:** to `~/.snowflake/at_ds_toolkit_setup.env`, never to the repo, so a re-run offers them back.
- **The last thing it prints** is the command below, with your names filled in.

1. **A Snowflake connection file** on your machine (`~/.snowflake/connections.toml`, or `config.toml`), with a connection that names your account, user, way of signing in, role and warehouse. The submit command uses the default connection, or the one `--connection` names. The warehouse runs the jobs' queries. No account name and no credential goes in the repo.
2. **A database and a schema** to work in. The role needs, on them: USAGE on the database and the schema, and on the schema CREATE SERVICE (a job is a service), CREATE STAGE (the job's code is uploaded to a Snowflake stage, created when missing), CREATE TABLE (fact 2) and CREATE EXPERIMENT (fact 3).
3. **A CPU compute pool** the role has USAGE on. A pool of the default instance family, `CPU_X64_S`, is enough.
4. **The toolkit's environment**, from the repo root: `uv sync`. It installs `snowflake-ml-python`, pinned to 2.10.0, the version runtime 3.1 ships ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)).

## The one command

From the repo root:

```bash
uv run python scripts/submit_proving_job.py --database MY_DB --schema MY_SCHEMA --compute-pool MY_POOL
```

- `--database`, `--schema`, `--compute-pool`: where the jobs run and what they create. Give the names as Snowflake shows them.
- `--runtime`: the runtime each job names, `3.1` unless given. Snowflake's docs show runtime versions given to a job both as `2.3` and as `2.3.0`; if Snowflake refuses `3.1`, give `--runtime 3.1.0`.
- `--connection`: the connection of the connection file to use, when it is not the default one.

The command prints the id of each job when it is submitted, waits for it to end, prints its log and its status, and ends with the line of each fact:

```
The facts:
Fact 1 (import the toolkit and a project folder) passed: ...
Fact 2 (write a table and read it into pandas) passed: ...
Fact 3 (log settings, metrics and files to a run) passed: ...
Fact 5 (the tuner with random search) passed: ...
Fact 5 (the tuner with Bayesian search) passed: ...
Fact 4 (a later job reads a logged file back) passed: ...
```

A fact that fails prints `failed:`, then the error's type and message on one line, and the facts after it still run. The error's traceback follows that line in the job's log, but not in the list of facts at the end. When a job stops before any fact, for example because the runtime is refused, the line of no fact is printed; the job's log above says why. Keep the whole output: the details in each passed line are the evidence the Snowflake module's calls rest on.

## What a pass and a failure look like

**Fact 1: the toolkit and a project folder.**
- *Pass:* the line names where `at_ds_toolkit` was imported from (a path inside the uploaded `at_ds_toolkit.zip`), where `stub_project` was imported from (a folder of the submitted directory), and the length of `pull.sql`, read as a file.
- *Failure:* `ModuleNotFoundError` names the package that could not be imported: `at_ds_toolkit` means the toolkit did not reach the job as an import; `stub_project` means the submitted directory is not on the import path; another package, such as `seaborn`, means runtime 3.1 lacks a package the toolkit needs. `FileNotFoundError` on `pull.sql` means the project folder's files did not arrive as files.

**Fact 2: a table into pandas and back.**
- *Pass:* the line says it wrote and read back 3 rows of `PROVING_JOB_TABLE`, the dtype of each column as it came back, and the first date as it came back. The integer, float and text columns, missing values included, read back equal to what was written; the dtypes may differ (Snowflake may hand back a small integer type), and the pipeline's hash of a row's key depends on them.
- *Failure:* a Snowpark error about privileges or the warehouse, or an `AssertionError` that shows which column read back differently.

**Fact 3: settings, metrics and a folder of files to a run.**
- *Pass:* the line lists the files of the run: `record/metrics.csv`, `record/plots/note.txt` (a file in a subfolder) and `record/settings.json`. In Snowsight, the run of `PROVING_JOB_EXPERIMENT` shows the four settings, with their dotted names such as `split.method`, and the two metrics.
- *Failure:* a Snowpark error about the CREATE EXPERIMENT privilege, an error on a dotted setting name, or `ValueError` naming the files the run lacks.

**Fact 4: a later job reads a logged file back.** Printed by the second job.
- *Pass:* the line says `record/settings.json` was downloaded from the run and holds the settings the first job logged.
- *Failure:* `FileNotFoundError` when nothing was downloaded, `ValueError` when the settings read back differ, or a Snowpark error. Fact 4 cannot pass when fact 3 failed.

**Fact 5: Snowflake's tuner, twice.** Two lines: random search, then Bayesian search. Each search runs 4 trials of LightGBM on made-up rows, tuning `num_leaves` and `learning_rate` and scoring the AUC on the validation rows; the Bayesian search draws `num_leaves` as a float, rounded in the trial, because it takes only uniform ranges.
- *Pass:* the line says 4 trials, lists the columns of the tuner's table of trials, shows the best trial, and names the type of the best model.
- *Failure:* `ModuleNotFoundError` for `snowflake.ml.modeling.tune` means the tuner is not in the runtime; an error from the tuner itself, for example about the search space or about resources, is printed as it came.

## Removing what the job creates

Everything the proving job creates is named with the prefix `PROVING_JOB`. Remove it, once the output is kept, in the database and schema given:

```sql
DROP TABLE PROVING_JOB_TABLE;           -- fact 2's table
DROP EXPERIMENT PROVING_JOB_EXPERIMENT; -- fact 3's Snowflake experiment, with its runs and their files
DROP STAGE PROVING_JOB_STAGE;           -- the Snowflake stage the jobs' code was uploaded to
SHOW SERVICES LIKE 'PROVING_JOB%';      -- the two jobs, PROVING_JOB_FIRST_... and PROVING_JOB_SECOND_...
DROP SERVICE PROVING_JOB_FIRST_...;     -- each job by the name shown, which ends with a suffix Snowflake added
```

Running the proving job again needs no removal first: the table is overwritten, and each run is named by its start time.

## What was checked, and what was not

The jobs, experiment and tuner calls were checked against `snowflake-ml-python` 2.10.0 as installed, and against Snowflake's docs, in December 2026. These were not confirmed before the job ran, and the job settled them:

- The value that names runtime 3.1 to a job: Snowflake's docs show `2.3.0` and `2.3` in their examples and name no 3.x value.
- That `snowflake.ml.modeling.tune` is in runtime 3.1: it is not in `snowflake-ml-python`. Snowflake's cookbook runs the tuner inside a job, but names no runtime.
- That a tuner's trial may be a plain function that uses data it closes over, with no `dataset_map`: Snowflake's examples hand the data to the trials through `dataset_map`, as `DataConnector`s over Snowpark DataFrames.
- The tuner in the runtime requires `TunerConfig.uses_snowflake_trainer`, which was learned from the first proving job, not from the docs. The trials fit LightGBM themselves, not through a distributed Snowflake trainer, so the job sets it to `False`. The pipeline's Snowflake tuner, `snowflake.tuner`, sets it to `False` too.
- The tuner in the runtime requires each trial to report its fitted model with its metrics: `context.report(metrics=..., model=model)`. The docs list the model as optional, but when the trials end the tuner opens the best trial's model file, and with no model reported it fails with `TypeError: expected str, bytes or os.PathLike object, not NoneType`. This was learned from the second proving job. The pipeline's Snowflake tuner reports each trial's hyperparameters as its model, since the pipeline makes the final fit itself.
- Not shown by the proving job, whose trial function was in its own script, which Ray pickles whole: a trial that calls the toolkit's own functions fails in Ray's worker process with `No module named 'at_ds_toolkit'`, unless the toolkit is pickled whole too. The first tuned job of the pipeline found this, and `snowflake.tuner` now pickles it whole (see [Running a stage as a Snowflake job](jobs.md#what-the-owner-proves-by-running-it)).
- That a setting with a dot in its name can be logged to a run.
- That `SHOW SERVICES` lists finished jobs.
