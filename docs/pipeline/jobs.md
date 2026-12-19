# Running a stage as a Snowflake job

From their own machine, the owner submits one command naming a project folder, a stage and a settings file. Snowflake runs the stage as a job: the pull and the features stage write their table, and an experiment logs its record to a run of the project's Snowflake experiment, where it outlives the job and shows in Snowsight. An end-to-end run is one job given three settings files that runs the pull, the features stage and an experiment in order, and an experiment batch is one job given a folder of experiment settings files; an end-to-end run given such a folder as its third runs the whole batch on one pull (see [Run an end-to-end run of a folder of experiments](#run-an-end-to-end-run-of-a-folder-of-experiments)). The register stage, which registers one finished run's model, is always a job of its own, never part of an end-to-end run or a batch, and has its own page: [the register stage](register.md).

Three pieces make it, and every stage run as a job uses them ([ADR 0005](../adr/0005-every-snowflake-call-sits-in-one-module.md)):

| Piece | Where | What it does |
| --- | --- | --- |
| The Snowflake module | `src/at_ds_toolkit/pipeline/snowflake.py` | Every Snowflake call of the pipeline, as plain functions: connect from the user's connection file, start a job's session, check each session (see [The session check](#the-session-check)), read a table into a pandas DataFrame, run the pull's SQL, write a DataFrame as a table with its table stamp, refusing a table it may not replace (see [The table stamp](#the-table-stamp)), check that a table exists, read a table's stamp and its rows, tune with Snowflake's tuner, log a record to a run, read the runs back into [the comparison table](comparison.md) and for `--skip-finished`, submit a job; for [`list_tables`](#list-the-tables-the-pipeline-wrote), read the schema's tables and the runs' settings, creating nothing; for [`check_grants`](grants.md#check-the-grants), read the session's warehouse and its role's grants, creating nothing; for the register stage, read a run's file back and register a model. No other module of the pipeline imports Snowflake, and a test fails if one does. |
| The job entry | `scripts/job_entry.py` | The one script a job runs. It takes a stage and the path of a settings file (three for an end-to-end run, or a folder of experiment settings files run as an experiment batch, alone or as an end-to-end run's third), calls the Snowflake module to run SQL, read, write and log, and calls the stage function between. |
| The submit command | `scripts/submit_job.py` | Run on the user's machine. It takes a project folder, a stage and a settings path, reads the git commit and passes it to the job, prints what the job will do and, before a job that writes a kept table or registers a model, waits for the user to type a name (see [The approval prompt](#the-approval-prompt)), and submits the job. |

The plain rules the two scripts share sit in the package, in `src/at_ds_toolkit/pipeline/job_rules.py`, with no Snowflake: the stages a job runs, the number of settings files each takes, the table stamp and whether a table may be written, the end-to-end check, the approval prompt's lines and the name to type, and the job rules run on a whole project folder (see [Job rules](#job-rules)), tested in `tests/pipeline/test_job_rules.py`.

## Job rules

A job rule is a fixed rule a job must pass before it reads or writes on Snowflake. The role's grants are the barrier, and they are listed on [the grants handover](grants.md); the job rules are a second line, which stops a mistake early with one line that names it ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). One function, `project_faults(project_folder)` in `job_rules.py`, runs every job rule on a project folder, with no connection, and returns the faults it finds, one line each, starting with the file at fault:

- the project settings, `project.yaml`, are checked (see [Project settings](settings.md#project-settings)): each setting that names a Snowflake object must be a plain upper-case name;
- every other settings file of the project folder, every `.yaml` or `.yml` file in its folders too, is checked as its stage checks it. Hidden files and folders and Python's caches are left out, as the submit command leaves them out of a job. A settings file is told by the setting only its stage has: a pull's has `sql`, the features stage's `feature_functions` and the register stage's `model_name`. Any other is an experiment's, wherever it is, and is resolved over its base file, so a fault of a base file is a fault of each ablation of it;
- a pull's `sql` must name a file in the project folder, not one outside it by `..` or by an absolute path;
- a pull's SQL must be one select that passes the SQL rule (see [The SQL rule](pull.md#the-sql-rule)): no semicolon, none of the refused words, no `system$`, `.nextval` or `$$`, every join with `on` or `using`, and every table named in full, as `DATABASE.SCHEMA.TABLE`, in the project's `source_database` or its `database`. It is checked once `project.yaml` passes, as it needs those two databases;
- the project's `functions.py` may import only `pandas`, `numpy`, `re`, `math` and `datetime`, and may not use `open`, `eval`, `exec`, `__import__`, `print`, `getattr`, `setattr`, `globals`, `locals`, `vars`, `compile` or `__builtins__`, called or not, nor any name or attribute that starts and ends with `__`; it is read, never imported, and gives every fault it has, one line each with its line number (see [what a project's functions may import and call](pull.md#what-a-projects-functions-may-import-and-call)).

A settings file with several faults gives only its first. The submit command runs these rules first, before it connects, and the job entry runs them first, inside the job, before it reads or writes; a fault stops either, with every fault listed. No setting or flag skips them. A faulty file stops every job of the project, not only a job that uses that file: a fault in an experiment settings file stops a pull too.

The user can run the same rules by themselves, with no connection, from the repo root:

```bash
uv run python scripts/check_project.py projects/customer_churn
```

It prints each fault, then how many were found, and fails. On the demo project it prints `No fault found in the project folder projects/customer_churn.` Its tests are `tests/pipeline/test_job_rules.py`, on the demo project and on a small faulty copy of it for each kind of fault, and `tests/test_check_project.py`, where a faulty project stops the submit command and the job entry before the stand-ins for the Snowflake module are called.

Two extras run it too: the pre-commit hook, on the demo project, and, in Claude Code, a hook that runs it after an agent edits a `.sql` file, a settings file or a `functions.py` of a project folder and shows the agent any fault. Claude Code also asks the user before an agent runs a submit command or edits a rule file. Both are on the [guardrails page](../guardrails.md#the-agents-hooks); neither is why the rules hold, since the submit command and the job entry run them always.

Each call in the Snowflake module is made as [the proving job](proving-job.md) made it in the user's account, where all five facts passed, but for running SQL, checking that a table exists, reading runs back and registering a model, which the proving job did not do (see [what the user proves by running them](#what-the-owner-proves-by-running-it), [the comparison table's list](comparison.md#what-the-owner-proves-by-running-it) and [the register stage's](register.md#what-the-owner-proves-by-running-it)). CI has no connection: its tests (`tests/test_pipeline_job.py`, `tests/test_pipeline_table_jobs.py`, `tests/test_pipeline_register_job.py`, `tests/test_list_tables.py`, `tests/test_check_grants.py`, `tests/pipeline/test_record.py`, `tests/pipeline/test_comparison.py`, `tests/pipeline/test_snowflake_tuner.py`, `tests/pipeline/test_snowflake_session.py`) run what needs none, with stand-ins for the Snowflake module's calls, or, to run the Snowflake module's own session check, table calls, logging and reading of runs, for the session and Snowflake's tracking (`tests/data/pipeline_snowflake.py`, whose stand-in session records each statement sent), and the user proves the rest by running the steps below.

## What a job does

The submit command:

1. runs every job rule on the project folder (see [Job rules](#job-rules)), and stops at a fault;
2. reads the project settings, `project.yaml` in the project folder (see [Project settings](settings.md#project-settings)), and checks them, and stops at a stage `keep_rows` does not allow (see [`keep_rows`](#keep_rows-whether-the-tables-remain));
3. checks that the settings file is in the project folder, or each of the three for an end-to-end run;
4. reads the git commit the project folder is at (`git rev-parse HEAD`), because a job has no git repository; a folder outside git gives none, and a line says so;
5. connects with the user's own Snowflake connection file and checks the session (see [The session check](#the-session-check)): it prints the role, database, schema and secondary roles, and stops when a secondary role is still active or when the connection's own database is not the project's `database`; then it works in the project's schema;
6. runs the grant check, a job rule, on the role, as `check_grants` does (see [The grant check at submit](#the-grant-check-at-submit)): it prints each grant the project needs that the role lacks, and stops at a grant the role holds beyond the list;
7. prints the role, the value of `keep_rows`, each table the job reads and writes and the tables that remain after it, and, before a job that writes a kept table or registers a model, waits for the user to type a name, and stops at any other answer (see [The approval prompt](#the-approval-prompt));
8. builds the job's directory: the job entry, beside the project folder's `.sql`, `.py`, `.yaml` and `.yml` files, in their folders, under `project/`, and prints one line for each other file of the project folder it left out (see [What is uploaded](#what-is-uploaded)); Python's caches and hidden files such as `.git` are left out and not named;
9. submits it on the project's compute pool, with its runtime named and the toolkit uploaded as an import, uploading it to the project's Snowflake stage, and passes the job entry the stage, the settings files, the role it found (`--role`) and the git commit; the job is named by its stage, such as `PIPELINE_EXPERIMENT` or `PIPELINE_END_TO_END`, to which Snowflake adds a unique suffix;
10. waits for the job to end, prints its log, and ends with its status.

The job entry, inside the job, first runs every job rule on the project folder copied into the job (see [Job rules](#job-rules)), and stops at a fault, and at a stage `keep_rows` does not allow, before it starts its session. Then it checks its own session, before it reads or writes anything (see [The session check](#the-session-check)). Then, for the experiment stage, it:

1. names the run by the settings file and the start time, in UTC, as `DROP_INCOME_20261215_150427` for `experiments/drop_income.yaml`, so running a settings file again never collides with an earlier run;
2. resolves the settings (`resolve_experiment_settings`: laid over the base file, checked, and given every default, see [Resolving, checking and filling](settings.md#resolving-checking-and-filling)), reads the table they name into a DataFrame, and runs the experiment ([`run_experiment`](experiment.md)) into a record folder on the job's disk;
3. logs the record to the run, in the Snowflake experiment the project settings name (created when it is missing): the resolved settings, the filled defaults among them, flattened to dotted names such as `split.seed`; `settings_hash`, the SHA-256 of the resolved settings as JSON with their names sorted, so it holds the filled defaults too; the metrics of the segment `(all rows)` of each row set, named by metric and row set, such as `auc_validation`, each once, the calibrated model's when calibration is on, leaving out a missing metric; and every file of the record folder, under `record/`;
4. ends the run as finished.

A metric, table or plot of the evaluation that fails does not fail the experiment: the run ends as finished, a failed metric is left out of the logged metrics as any missing metric is, and the record logged holds `failed_outputs.txt` (see [What stops an experiment and what does not](experiment.md#what-stops-an-experiment-and-what-does-not)).

**A failed experiment** is logged too. When anything else fails, a settings file that fails its check among them, the traceback goes into the record as `traceback.txt` with a last line of `log.txt` naming the error, the record is logged to the run as above (with no metrics, and with no settings when the settings file could not be read or failed its check), and the run ends as failed. The error is then raised again, so the job ends failed too. When logging itself fails part-way, the run is ended as failed before that error is raised, so no run is left running: Snowflake's tracking holds one active run for the whole job, and a run left running would stop every later experiment of a batch job at its start.

The job entry, for the pull:

1. reads the pull settings and checks them;
2. checks whether the table `write_table` names may be written, from its table stamp and `overwrite` (see [The table stamp](#the-table-stamp)), before its SQL runs: a table that exists and may not be replaced stops the pull with one line, such as `The table CUSTOMER_CHURN already exists: give the table a new name, or set overwrite: true to replace it.`;
3. reads the SQL file `sql` names and holds it to the SQL rule again (see [The SQL rule](pull.md#the-sql-rule)), then wraps it with a limit, `max_rows + 1` rows or `limit_rows`, runs it and reads its rows into a DataFrame; more than `max_rows` rows stop the pull with one line before any treatment function runs, and the row count is printed against `max_rows`, with a subset said to be one (see [Row limits](pull.md#row-limits));
4. applies the treatment functions ([`run_pull`](pull.md)) and writes the result as the table `write_table` names, with the pull's table stamp, and prints a line with its rows and columns. `write_table` checks again before it writes. The table is a transient table under `keep_rows: tables` and a temporary table, with no stamp, under `temporary_tables` (see [`keep_rows`](#keep_rows-whether-the-tables-remain)). Under `none` the pull writes no table and checks none: it hands its rows on to the features stage, and prints `The pull handed on 4,978 rows and 21 columns to the features stage, writing no table.`

For the features stage it does the same, but reads the table `read_table` names in place of running SQL, and applies the feature functions ([`run_features`](features.md)). Whether its table may be written is checked before the table is read. Its settings check refuses a `write_table` that is its own `read_table`, as the stage would replace the table it reads.

Every table name in a settings file must be a plain upper-case Snowflake name, as `CUSTOMER_CHURN`, or the settings check stops the job (see [Table names](settings.md#table-names)). Every read, write and check that a table exists names the project's `database` and `schema` with the table, so none relies on the session's current database or schema.

**An end-to-end run** is one job given three settings files: the pull's, the features stage's and an experiment's. Before anything runs it reads and checks all three, and checks that the features stage reads the table the pull writes and the experiment reads the table the features stage writes; a mismatch stops it with one line naming both tables, so a refresh never trains on an old table. Then it runs the pull, the features stage and the experiment, in that order, each as it runs alone; under `keep_rows: temporary_tables`, each still reads the table the stage before wrote, a temporary table of the job's own session. Under `none` no table is written or read: the pull hands its rows to the features stage, and the features stage its rows to the experiment, or to each experiment of a folder, in the job's memory (see [`keep_rows`](#keep_rows-whether-the-tables-remain)). The first stage that fails stops the run, and no stage after it runs: a pull whose table already exists leaves the features stage and the experiment unrun. A failed experiment is logged failed as above. The register stage is never part of an end-to-end run: registering is always a job of its own.

## `keep_rows`: whether the tables remain

The project setting `keep_rows`, in `project.yaml`, says whether the rows of the pull's and the features stage's tables rest in Snowflake after the job ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). It is required, with no default (see [its entry on the settings page](settings.md#keep_rows)):

| `keep_rows` | The tables | The stages a job may run |
| --- | --- | --- |
| `tables` | kept, as transient tables, each with its table stamp | every stage |
| `temporary_tables` | temporary tables, with no table stamp, which Snowflake removes when the job's session ends | an end-to-end run, and the register stage |
| `none` | none written: the rows pass from stage to stage in the job's memory | an end-to-end run, and the register stage |

`write_table` takes the table type and passes it to `write_pandas`: `transient` under `tables`, `temporary` under `temporary_tables` (`table_type_for` in `job_rules.py`). **A transient table lasts until it is dropped**, as any table does: the name says only that, once it is dropped or replaced, its rows are gone within a day, as Snowflake keeps no Fail-safe copy of it. It cannot be brought back once dropped, only pulled again. A table a pipeline from before `keep_rows` wrote is a permanent table, and is replaced by a transient one the next time its settings file replaces it.

Under `temporary_tables` and `none` no table outlives the job, so a pull, a features stage, an experiment or an experiment batch submitted alone would write a table no later job can read, or look for one that is gone. Each is refused, by the submit command before it connects and again by the job entry before its session starts, with one line (`check_stage_allowed`):

```text
Under keep_rows: temporary_tables no table outlives the job, so the pull stage cannot run alone: submit an end-to-end run.
```

**Under `none`** an end-to-end run writes no table and reads none of its own: the pull and the features stage return their rows as well as writing them, and under `none` the job entry hands them on in its memory in place of writing them. The pull hands its rows to the features stage, and the features stage hands its rows to the experiment, or to each experiment of a folder, in turn. Only the pull's SQL reads a table, its source. The table names stay in the settings files, `write_table`, `read_table` and `table`, and are still checked to match from stage to stage before the pull runs, so the same settings files run under every value of `keep_rows`, and a project switches from tries to a kept run by changing `keep_rows` alone. An experiment's record still names its `table`, though no table of that name was read. **The rows an experiment sees under `none` keep pandas' dtypes**, those the pull's SQL result, the treatment functions and the feature functions gave them, which may differ from the dtypes Snowflake gives back when a table is read, as under `tables` and `temporary_tables`: a column may come back from a table as another integer or decimal type, or a date as another type. So a try under `none` and a kept run of the same settings files may differ in a column's dtype, and through it in what the experiment does with that column.

The register stage is allowed under every value, as it reads a run and no table. A temporary table gets no table stamp, as it is never replaced nor listed. A name that a table already has is refused under `temporary_tables`, kept or not, whatever its stamp and `overwrite`, as a temporary table of that name would hide it for the job's session: `The table CUSTOMER_CHURN already exists, and under keep_rows: temporary_tables a temporary table of that name would hide it for the job's session: give the table a new name.` So a project that switches from `tables` to `temporary_tables` gives its tables new names, or drops the kept ones by hand first.

Not yet proven in the account: that a temporary table is gone when a job's session ends, that an experiment, and Snowflake's tuner, can read a temporary table written earlier in the same job, and that a kept table shows as transient (see [What the user proves by running it](#what-the-owner-proves-by-running-it)).

## What is uploaded

Rows of real data rest only in tables of the data science database that a settings file names ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). The job's directory, which the submit command uploads to the project's Snowflake stage, holds only the job entry and the project folder's `.sql`, `.py`, `.yaml` and `.yml` files, in their folders: the pull's SQL, `functions.py` and the settings files are all a job reads. Any other file of the project folder, such as a csv or a notebook left there, is left out, so it never reaches the Snowflake stage, and the submit command names it, before it submits, by its path in the project folder:

```text
Left out of the upload, as not a .sql, .py, .yaml or .yml file: explore.ipynb
Left out of the upload, as not a .sql, .py, .yaml or .yml file: rows.csv
```

A file you expected the job to use and see named here is one the job cannot read: give it one of the four extensions, or move what it holds into one of the files the job reads. On the demo project the command names no file. Python's caches and hidden files and folders, such as `.git`, are left out too and not named. The test is in `tests/test_pipeline_job.py`: a project folder with a csv and a notebook gives a job's directory without them, and the command's output names both.

The one place on the user's machine rows may be: a notebook may read a kept table into memory, under the same role the jobs run as. It never saves the rows to a file, and it is never committed with outputs: the pre-commit hook refuses a data file and a notebook with outputs anywhere in the repo (see [the guardrails page](../guardrails.md#the-pre-commit-hook)).

## The table stamp

Every kept table the pipeline writes carries a **table stamp**: the note that says which project, stage and settings file wrote it. A temporary table, under `keep_rows: temporary_tables`, carries none. It is one line of JSON, which `write_table` sets as the table's comment in a second statement, after the write, as `write_pandas` takes no comment:

```json
{"project": "CUSTOMER_CHURN", "stage": "pull", "settings_file": "pull.yaml", "git_commit": "3eabaf9...", "written": "2026-12-18T14:05:09+00:00"}
```

The project is the project's Snowflake experiment, `snowflake_experiment` in `project.yaml`; the stage is `pull` or `features`; the settings file is its path in the project folder, with `/`; the git commit is the one the submit command passed, or `null` when it found none; and the time written is in UTC, to the second. The table of a pull with `limit_rows` has one more key, `"limit_rows": 100`, the subset's size (see [Row limits](pull.md#row-limits)); a stamp with no `limit_rows` is not a subset. The features stage's stamp has it too when the table it read was a subset: it takes `limit_rows` from the table stamp of its `read_table`, so its table says it is a subset, a features stage run alone among them. Snowsight shows the stamp as the table's comment, and `SHOW TABLES LIKE 'CUSTOMER_CHURN'` gives it in its `comment` column.

`write_table` itself decides whether a table may be written, before every write, so no caller can forget. A table is replaced only by the settings file its table stamp names, and only when that settings file says `overwrite: true`:

| The table | `overwrite` | What `write_table` does |
| --- | --- | --- |
| does not exist | `true` or `false` | writes it |
| exists, and its stamp names the same project, stage and settings file | `true` | replaces it, whatever its git commit and time |
| exists, and its stamp names the same project, stage and settings file | `false` | refuses: `The table CUSTOMER_CHURN already exists: give the table a new name, or set overwrite: true to replace it.` |
| exists, and its stamp names another project, stage or settings file | `true` or `false` | refuses: `The table CUSTOMER_CHURN was written by the pull settings file pull_2027.yaml of the project CUSTOMER_CHURN: only the settings file its table stamp names may replace it, so give the table a new name.` |
| exists with no stamp, such as a source table or a table made by hand | `true` or `false` | refuses: `The table CUSTOMER_CHURN has no table stamp, so the pipeline did not write it, and it is never replaced: give the table a new name.` |

A refused table is left as it was. The decision is a plain function of the job rules, `write_decision`, tested in `tests/pipeline/test_job_rules.py` with no connection; `write_table` reads whether the table exists and its stamp (`read_table_stamp`), and applies the decision (`table_write_decision`). The pull and the features stage make the same check before they run their SQL or read their table, so a stage whose table may not be written stops before it reads. A comment that is not a whole table stamp counts as none. The settings file is named by its path, so a settings file that is renamed or moved is another settings file, and does not replace the tables it wrote under its old name.

The table stamp is a job rule, not the barrier: anyone whose role may change the table may change its comment ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). Not yet proven in the account: that the role may set a comment on a table it wrote, and that `information_schema.tables` gives the comment back as it was set (see [What the user proves by running it](#what-the-owner-proves-by-running-it)).

## The session check

Every session of the pipeline is checked as it starts: the submit command's, by `snowflake.connect`, and the job's, by `snowflake.job_session`. Both call one function of the Snowflake module, `check_session`, which runs `USE SECONDARY ROLES NONE`, so that only the grants of the session's own role count, then reads the role, the database, the schema, the secondary roles and the session's warehouse in one query, and prints the first four. In a job these are the first lines of the log:

```text
Role: AT_DS_TOOLKIT_ROLE
Database: AT_DS_TOOLKIT
Schema: PIPELINE
Secondary roles: none
```

The submit command prints the same four lines for its own session, before it uploads anything. The check refuses to go on, with one line, in each of these cases; the lines are printed first, so the log shows what was found:

| Where | When | The line |
| --- | --- | --- |
| Both | a secondary role is still active after `USE SECONDARY ROLES NONE` | `A secondary role is still active, ANALYST: the session must run as the role AT_DS_TOOLKIT_ROLE alone, and USE SECONDARY ROLES NONE did not switch it off.` |
| The submit command | the connection's own database, the one the connection file names, is not the project's `database` | `The connection's database is OTHER_DATABASE, not AT_DS_TOOLKIT, the project's database: the connection file and project.yaml must name the same data science database.` |
| The job | its role is not the one the submit command found and passed | `The job's role is OTHER_ROLE, not AT_DS_TOOLKIT_ROLE, the role the submit command found.` |
| The job | its database is not the project's `database` | `The job's database is OTHER_DATABASE, not AT_DS_TOOLKIT, the project's.` |
| The job | its schema is not the project's `schema` | `The job's schema is OTHER_SCHEMA, not PIPELINE, the project's.` |

So the connection file must name the data science database (`database = "AT_DS_TOOLKIT"` in the connection's section of `~/.snowflake/connections.toml`): a connection with no database, or another one, stops the submit command. A job's session is used as Snowflake starts it, in the database and schema the job was submitted to, and is never moved; the check is what makes sure that is the project's. No setting or flag skips the check. It is a job rule, not the barrier: the role's grants are ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)).

## The grant check at submit

Right after the session check, before the approval prompt and before anything is uploaded, the submit command runs the grant check, the job rule of [`check_grants`](grants.md#check-the-grants), on the session's role: what the project needs, from the project settings, the session's warehouse and the tables of the pull's SQL (`project_needs`), read against the rows of `SHOW GRANTS TO ROLE` (`snowflake.role_grants`) by `grant_lines`. So a role that has grown is noticed the next time the user submits.

- **A grant beyond the list stops the command**, with one line that counts them, then each grant's own line, as `check_grants` prints it:

  ```text
  The role AT_DS_TOOLKIT_ROLE holds 1 grant beyond the list: the job is not submitted.
  Beyond the list: USAGE on role ANALYST: a role granted to this one, and the role must be given no other role.
  ```

- **A missing grant is printed and does not stop it**, such as `Missing grant: CREATE MODEL on schema AT_DS_TOOLKIT.PIPELINE.`: the job fails by itself and says so. `check_grants` is the command to run for the full list.

A session with no warehouse stops it, as in `check_grants`, as a pull's SQL runs on the session's warehouse. The grant check sends one statement a job, the `SHOW GRANTS TO ROLE`, and changes nothing in Snowflake: the role and the warehouse come from the session query the submit command sends anyway, to find the role it passes to the job (`snowflake.current_role_and_warehouse`). No setting or flag skips it. The tech team takes away a grant beyond the list, or the user asks them why it is there; the check is not the barrier, the grants are ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). It is tested in `tests/test_pipeline_job.py`, with the stand-in session giving grant rows: an extra grant stops the command before the upload, and a missing one is printed and does not.

## The approval prompt

Before every job, once its session is checked and before anything is uploaded, the submit command prints what the job will do: the role it runs as, the value of `keep_rows`, each table it reads and each table it writes, all named in full, and, when it writes a table, the tables that remain after it. First it decides each table the job writes, with the same decision `write_table` makes (`write_decision`, through `snowflake.table_write_decision`): a table the job may not write stops the command there, before any line of the prompt, with the one line that says why, such as `The table CUSTOMER_CHURN already exists: give the table a new name, or set overwrite: true to replace it.` A table the decision replaces is said to be replaced, with the time its table stamp says it was written and its rows, as Snowflake counts them; any other table it writes is said to be new. For the demo project's pull, when the pull has run once before and `pull.yaml` says `overwrite: true`:

```text
The job runs as the role AT_DS_TOOLKIT_ROLE.
It runs with keep_rows: tables.
It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.
It replaces AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a table that exists: written 2026-12-01T09:30:00+00:00, 4,978 rows.
The tables that remain after the job: AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a transient table.
Type CUSTOMER_CHURN to submit the job, or anything else to stop:
```

Under `keep_rows: temporary_tables`, an end-to-end run of the demo project says each table is temporary and that none remains, and asks nothing:

```text
The job runs as the role AT_DS_TOOLKIT_ROLE.
It runs with keep_rows: temporary_tables.
It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.
It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN.
It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1.
It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN, a temporary table.
It writes AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1, a temporary table.
No table remains after the job: Snowflake removes its temporary tables when the job's session ends.
```

Under `keep_rows: none`, it says the job reads only the pull's source and writes no table, decides no table, and asks nothing:

```text
The job runs as the role AT_DS_TOOLKIT_ROLE.
It runs with keep_rows: none.
It reads AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW.
It writes no table.
No table remains after the job: under keep_rows: none the rows pass from stage to stage in the job's memory.
```

The tables read come from the settings: a pull's from its SQL (the tables after each `from` and `join`), the features stage's `read_table` and an experiment's `table`, or each experiment's of a batch. An end-to-end run lists the three stages' tables, in order. The register stage reads its run, named with the project's Snowflake experiment, and no table (see [The signature](register.md#the-signature)); it writes no table, and a last line names the model, the version and the run. A table that exists is replaced only when its table stamp and `overwrite` allow (see [The table stamp](#the-table-stamp)), and the job decides it again before it reads and before it writes.

Then, before a job that writes or replaces a kept table, or registers a model, it waits for the user to type a name:

| The job | The name to type |
| --- | --- |
| a pull, a features stage or an end-to-end run, under `keep_rows: tables` | the first table it writes, as its settings file names it, such as `CUSTOMER_CHURN` |
| an end-to-end run under `keep_rows: temporary_tables` | none: no table it writes is kept |
| an end-to-end run under `keep_rows: none` | none: it writes no table |
| the register stage, under every value of `keep_rows` | the model's name, `model_name` |
| an experiment, alone or a batch | none: it prints the same lines and asks nothing |

A job that keeps no table and registers nothing asks nothing, so that the prompt is read when it matters.

The answer is compared exactly: any other answer, `customer_churn` or the name with a space after it among them, stops the command before anything is uploaded, with `The answer was 'customer_churn', not CUSTOMER_CHURN: the job is not submitted.` With no terminal on standard input, as when an answer is piped in, a job that needs the name is refused before anything is read: `The job waits for CUSTOMER_CHURN to be typed, and standard input is not a terminal: ...`. The submit command has no argument, and the settings no setting, that skips the prompt.

**The typed approval does not stop an agent that can type into a terminal.** An agent that runs the submit command in a terminal can type the name itself; GitHub Copilot can. It makes sure the user sees a job before it starts, when the user runs the command; it is not a barrier against an agent. Claude Code asks the user before an agent runs a submit command (see [the guardrails page](../guardrails.md#the-agents-hooks)), and the steps for Copilot are on [the toolkit as a copy in another repo](copy-in-another-repo.md): each is set up beside the prompt, not in place of it.

The lines and the name are plain functions of the job rules, `approval_lines` and `approval_name`, tested in `tests/pipeline/test_job_rules.py` with no connection; the prompt itself is tested through the submit command in `tests/test_pipeline_job.py`, with a stand-in for the terminal. A table's rows are its `row_count` in the project database's own `information_schema.tables` (`snowflake.table_row_count`), so no row is read. Not yet proven in the account: that `row_count` gives a table's rows as `write_table` left them.

## Run the demo project as jobs

Set up once, as for the proving job (see [What to set up](proving-job.md#what-to-set-up)): the setup wizard, `bash scripts/setup_snowflake.sh`, makes the connection, the database and schema, the compute pool and the grants. The role needs CREATE SERVICE, CREATE STAGE, CREATE TABLE and CREATE EXPERIMENT on the schema, which the wizard grants. In an enterprise account, where a tech team sets up the role, the grants are on [the grants handover](grants.md), and the wizard is not run.

1. **Name your Snowflake objects in the project settings.** `projects/customer_churn/project.yaml` holds the names the wizard offers: database `AT_DS_TOOLKIT`, schema `PIPELINE`, compute pool `AT_DS_TOOLKIT_POOL`. Change any you named otherwise; the demo's source database, `source_database`, is the same `AT_DS_TOOLKIT`, as the demo csv is loaded into it in step 2. If you change `database` or `schema`, change them in `pull.sql` too, which names its table in full. The Snowflake stage `CUSTOMER_CHURN_JOBS` and the Snowflake experiment `CUSTOMER_CHURN` are created when they are missing.

2. **Load the demo csv into a table, once.** The demo pull's SQL, `pull.sql`, reads every column of `AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW`, the demo csv as a table, named in full as the SQL rule requires (see [The SQL rule](pull.md#the-sql-rule)). A real project's pull reads tables that are already there; the demo's must be written once, from your machine, from the repo root, with the csv read as the tests read it:

   ```python
   import pandas as pd
   from at_ds_toolkit import pipeline
   from at_ds_toolkit.pipeline import snowflake
   from at_ds_toolkit.pipeline.job_rules import table_stamp

   names = pipeline.read_settings("projects/customer_churn/project.yaml")
   session = snowflake.connect("at_ds_toolkit", names["database"], names["schema"])
   data_df = pd.read_csv("data/customer_churn.csv", converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
   stamp = table_stamp(names["snowflake_experiment"], "load", "data/customer_churn.csv", None)
   snowflake.write_table(session, data_df, names["database"], names["schema"], "CUSTOMER_CHURN_RAW", stamp, overwrite=False)
   ```

   Give your connection's name in place of `at_ds_toolkit`, or `None` for the default connection. `connect` checks the session as the submit command does (see [The session check](#the-session-check)), so it prints four lines and stops when the connection's database is not the project's. `write_table` writes as the proving job's fact 2 wrote, so the column names keep their lower case and the three dates stay dates. Loading the csv with Snowsight's own loader would make the column names capitals, which the demo project's functions do not know. The table carries a table stamp that names the load, as every table `write_table` writes does; running these lines again is refused, as the table exists.

3. **Run the pull.** From the repo root:

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn pull pull.yaml --connection at_ds_toolkit
   ```

   The command prints what the job reads and writes, and waits: type `CUSTOMER_CHURN` and press Enter (see [The approval prompt](#the-approval-prompt)). The job's log shows a line for each treatment function, ending `The pull wrote the table CUSTOMER_CHURN: 4,978 rows and 21 columns.`, and the command ends with `Job ... ended with status DONE.` Submit it again and it ends failed, with `The table CUSTOMER_CHURN already exists: ...` in its log, and the table is left as it was.

4. **Run the features stage.**

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn features features.yaml --connection at_ds_toolkit
   ```

   Type `CUSTOMER_CHURN_FEATURES_V1` when asked. Its log ends `The features stage wrote the table CUSTOMER_CHURN_FEATURES_V1: ...`. That is the table the demo experiments read.

5. **Submit the experiment.** From the repo root:

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn experiment experiments/base.yaml --connection at_ds_toolkit
   ```

   - The first argument is the project folder, the second the stage, `experiment`, and the third the settings file's path in the project folder. Any experiment settings file of the folder may be given, such as `experiments/drop_income.yaml`.
   - `--connection`: the connection of the connection file to use, when it is not the default one.

   The command prints the table the experiment reads, and asks nothing, as an experiment writes no table. It prints the job's id, waits, prints the job's log and ends with `Job ... ended with status DONE.` The experiment's log lines end with the lift table of the test rows and the main metric on the test rows and on the validation rows, as it ends in a notebook (see [Reading the results on the test rows](experiment.md#reading-the-results-on-the-test-rows)), and one line more says where the record went:

   ```text
   The lift table of the test rows:
    decile   n  n_positive  target_rate  lift  lift_low  lift_high  cumulative_share  capture_rate  cumulative_lift
         1 104          65        0.625 2.498     2.114      2.845             0.100         0.250            2.498
         ...
        10 103           5        0.049 0.194     0.084      0.434             1.000         1.000            1.000
   auc on the test rows: 0.7970, on the validation rows: 0.7902 (the main metric).
   Logged the record to the run BASE_... of the Snowflake experiment CUSTOMER_CHURN, finished.
   ```

   The numbers are those of the demo csv run in a notebook; on the table the pull wrote they may differ a little.

6. **Run the three as one end-to-end run.** Steps 3 to 5 have written both tables, so first drop them, or the pull stops at once (see [A refresh](#a-refresh) for the other ways):

   ```sql
   DROP TABLE CUSTOMER_CHURN;
   DROP TABLE CUSTOMER_CHURN_FEATURES_V1;
   ```

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn end_to_end pull.yaml features.yaml experiments/base.yaml --connection at_ds_toolkit
   ```

   The stage is `end_to_end`, and the three settings files follow it in order: the pull's, the features stage's and the experiment's. Type `CUSTOMER_CHURN`, the first table it writes, when asked. The job, `PIPELINE_END_TO_END_...`, logs the pull's lines, then the features stage's, then the experiment's, ending as step 5 ends. Submit the same command again without dropping the tables and it ends failed at once, with `The table CUSTOMER_CHURN already exists: ...`: the features stage and the experiment never run, and no run is logged.

## A refresh

A refresh, running the pull, features and experiment stages again on newer data, needs nothing new: it is an end-to-end run. Choose one of two ways:

- **New table names (the safer way).** Copy `pull.yaml` and `features.yaml` with new names in `write_table`, such as `CUSTOMER_CHURN_2027_01` and `CUSTOMER_CHURN_FEATURES_V1_2027_01`, point the features copy's `read_table` at the new pull table, and write an experiment settings file whose `table` is the new features table: an ablation of the base that sets only `table` will do. Submit the end-to-end run with the three copies. The old tables stay, so the experiments run on them can still be repeated.
- **`overwrite: true`.** Set `overwrite: true` in `pull.yaml` and `features.yaml` and submit the same end-to-end run. The tables are replaced, so an experiment run on the old rows can no longer be repeated on them. Only the settings file a table's stamp names replaces it (see [The table stamp](#the-table-stamp)): a copy of `pull.yaml` under another name, with the same `write_table`, is refused.

Either way, the end-to-end run checks before the pull runs that each stage reads the table the one before it writes, so a forgotten table name stops the run with one line instead of training on the old table.

## What to look for in Snowsight

Open the Snowflake experiment `CUSTOMER_CHURN` in Snowsight's experiments page (under AI & ML), in the project's database and schema. It holds one run per experiment submitted.

- **The run**, named `BASE_<start time>`, with the status finished.
- **Its settings**, which Snowsight labels "Parameters": every resolved setting, by its dotted name, such as `seed`, `split.method`, `split.test_rate` and `hyperparameters.num_leaves`, a list such as `features` as its text, and `settings_hash`. They hold the defaults the settings file leaves out, such as `top_shares` and `split.by`. Two runs of the same resolved settings have the same `settings_hash`.
- **Its metrics**: the metrics of all the rows of each row set, such as `auc_training`, `auc_validation` and `auc_test`, `log_loss_validation`, `lift_top_0.1_test` and `capture_rate_top_0.1_test`, and `precision_at_0.5_validation` for a threshold of 0.5. Judge the model by the test rows; the gap between `auc_training` or `auc_validation` and `auc_test` shows overfitting. Select runs to compare them side by side.
- **Its files**, which Snowsight labels "Artifacts", under `record/`: every file of the record (see [The record](experiment.md#the-record)), `settings.yaml`, `metrics.csv`, `metrics_key.csv`, the tables, the plots, for LightGBM its built-in importance, `model.pkl`, `treatment.json`, `log.txt` and `run_facts.yaml`, whose `git_commit` is the commit the submit command read.

What each metric and each file means, what a good or bad value looks like and where to find it is on [The metrics, and where to find them](metrics.md).

To see a failed run, save a copy of `experiments/base.yaml` as `typo.yaml` in the project folder, beside `project.yaml` and outside `experiments/`, with a misspelt setting added, such as `sed: 8`, and submit it, naming `typo.yaml`. The job ends failed; the run `TYPO_<start time>` has the status failed, no settings, as its settings file failed its check, and `record/traceback.txt` and `record/log.txt`, whose last line is `The experiment failed: ValueError: Unknown experiment setting 'sed'.` The copy stays out of `experiments/` because the demo project's tests run every settings file of that folder, and a misspelt one would fail them; outside it, no test reads it.

## Run an experiment batch as a job

Give the submit command a folder of experiment settings files in place of one file, and the job runs them as an [experiment batch](batch.md), in one job:

```bash
uv run python scripts/submit_job.py projects/customer_churn experiment experiments --connection at_ds_toolkit
```

The job entry runs every `.yaml` file of the folder, the base file among them, one at a time, in name order, as the plain experiment batch does. For each, it prints `Experiment 2 of 11: calibrated.yaml`, then runs it as it runs one settings file (see [What a job does](#what-a-job-does)): it reads the table the settings name, runs the experiment, tuned by Snowflake's tuner when it has a `tune` section (see [Run the demo project's tuned experiment as a job](#run-the-demo-projects-tuned-experiment-as-a-job)), and **logs its record to its own run as soon as it ends**, finished or failed. So the runs that finished survive a job that is killed part-way, by a timeout or by hand. An experiment that fails stops none after it.

The job ends with a closing table, printed in its log: the columns of the [experiment batch's closing table](batch.md#the-closing-table), `test_value` then `validation_value` among them, and `run_name`, the run each experiment was logged to. `status` is `finished`, `failed` or `skipped`. When any experiment failed, the job then ends failed, so `Job ... ended with status FAILED` says to read the table.

### Run it again with `--skip-finished`

When a batch job was killed part-way, or some of its experiments failed and have been fixed, submit the same folder again with `--skip-finished`:

```bash
uv run python scripts/submit_job.py projects/customer_churn experiment experiments --connection at_ds_toolkit --skip-finished
```

Before the first experiment, the job reads the runs of the project's Snowflake experiment once. Each settings file is then resolved, and skipped when the Snowflake experiment already holds a **finished** run of that file with the **same `settings_hash`**, the hash of its resolved settings, which hold every default it leaves out ([ADR 0007](../adr/0007-resolved-settings-hold-every-default.md)). The skip decision, the settings logged and the record all start from the same resolved settings:

- A run is of a settings file when its name is the file's name, upper-cased, then a start time: `DROP_INCOME_20261215_150427` is a run of `drop_income.yaml`, and `DROP_INCOME_V2_...` is not.
- A settings file whose resolved settings changed since its finished run, by an edit to it or to its base file, or by a change to a default it relies on, such as the default top shares, has a new hash and runs again.
- A settings file whose only runs failed runs again.
- A settings file that cannot be resolved, one that fails its check among them, is never skipped: it runs, fails, and is logged as failed, with no settings.

**The first `--skip-finished` batch after the resolved settings came to hold every default reruns every settings file once.** A run from before then has a hash of its settings without the defaults, which no settings file's hash now matches, and its logged settings lack the defaults. From the runs of that batch on, a settings file is skipped as above.

A skipped experiment reads no table and logs no run. Its row of the closing table has the status `skipped`, and its `run_name` is the finished run that skipped it, the latest when there are several. `--skip-finished` is given only with a folder; with one settings file the submit command stops before it connects.

To see it on the demo project: submit the folder, cancel the job in Snowsight once two or three runs show as finished (or wait for the job to end), then submit it again with `--skip-finished`. The experiments whose runs finished show as `skipped` in the closing table, and the rest run. Edit one finished settings file, such as `fewer_leaves.yaml`'s `num_leaves`, and submit again with `--skip-finished`: that file runs again, and the others are skipped.

## Run an end-to-end run of a folder of experiments

An end-to-end run's third settings path may be a folder of experiment settings files in place of one file, so that a whole experiment batch shares one pull: the job runs the pull, then the features stage, then every experiment of the folder on the table the features stage wrote. For the demo project, once its two tables are dropped as in step 6 of [Run the demo project as jobs](#run-the-demo-project-as-jobs):

```bash
uv run python scripts/submit_job.py projects/customer_churn end_to_end pull.yaml features.yaml experiments --connection at_ds_toolkit
```

- **Before the pull runs**, every `.yaml` file of the folder is resolved, and each must read the table the features stage writes. One that reads another table stops the run with one line naming the settings file and both tables, such as `The experiment experiments/old_table.yaml reads CUSTOMER_CHURN_FEATURES_V0, not CUSTOMER_CHURN_FEATURES_V1, the table the features stage writes.`; one that fails its check stops it too, with a line naming the file, then its check's line, such as `The experiment settings file experiments/bad_seed.yaml fails its check: Setting 'seed' must be a whole number, ...`. So nothing is pulled for a batch that cannot run.
- **The experiments run as the [batch job](#run-an-experiment-batch-as-a-job) runs them**: one at a time, in name order, each logged to its own run as it ends, an experiment that fails stopping none after it, and the closing table printed at the end. When any experiment failed, the job then ends failed.
- **`--skip-finished` is refused** with an end-to-end run, by the submit command and by the job entry: an end-to-end run always pulls, so it runs every experiment of its folder on the rows it pulled.

Given one file, an end-to-end run runs that one experiment, as in step 6.

## Run the demo project's tuned experiment as a job

An experiment with a `tune` section is tuned by Snowflake's tuner when it runs as a job: the job entry passes `snowflake.tuner` to the experiment stage. Outside a job, in a notebook or a test, the plain random search tunes it (see [Tuning](experiment.md#tuning)).

| Where the experiment runs | Its tuner | `search: random` | `search: bayes` |
| --- | --- | --- | --- |
| A notebook, a test, CI | the plain random search, `random_search` | runs | stops with one line |
| A Snowflake job | Snowflake's tuner, `snowflake.tuner` | Snowflake's random search, seeded with the experiment's seed | Snowflake's Bayesian search, with each range of two integers rounded inside the trial |

With the table written (step 2 above):

1. **Submit the tuned experiment**, `tuned.yaml`, an ablation of the base that tunes `num_leaves` and `learning_rate` with 20 trials of Snowflake's Bayesian search (`search: bayes`):

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn experiment experiments/tuned.yaml --connection at_ds_toolkit
   ```

   The job's log has the line `Tuned with 20 trials of bayes search, each scored by auc on the validation rows: the best scored ..., with num_leaves ..., learning_rate ....`, and ends as for the base experiment.

2. **Submit it with the random search.** Save a copy of `experiments/tuned.yaml` as `tuned_random.yaml` in the project folder, beside `project.yaml` and outside `experiments/`, with `search: random` in place of `search: bayes` and `base: experiments/base.yaml` in place of `base: base.yaml`, since a base file is found from the folder of the file that names it. Submit it as above, naming `tuned_random.yaml`:

   ```bash
   uv run python scripts/submit_job.py projects/customer_churn experiment tuned_random.yaml --connection at_ds_toolkit
   ```

   The copy stays out of `experiments/` because the demo project's tests run every settings file of that folder and expect only `tuned.yaml` among them to be tuned; outside it, no test reads it, so keep it or delete it. A test checks that such a copy is `tuned.yaml` with the random search. Outside a job the plain random search stops `tuned.yaml` itself, on `search: bayes`.

In Snowsight, each run, `TUNED_<start time>` and `TUNED_RANDOM_<start time>`, holds `record/trials.csv`: a row per trial, with its number (`trial`), `num_leaves` as a whole number from 2 to 63, `learning_rate` from 0.01 to 0.2, and its `score`, the same columns as the plain random search writes. Under the Bayesian search, in the `TUNED_` run, `num_leaves` is the rounded value the trial was fitted with. The settings logged to the run (Snowsight's "Parameters") are the resolved settings as written, the `tune` section among them, not the best trial's values: those are in `trials.csv` and in the tuning line of `log.txt`, and the model in `record/model.pkl` is the pipeline's fit with them.

## List the tables the pipeline wrote

After several pulls the schema holds tables the user would otherwise have to keep track of by hand. One command lists them, from the repo root, with a connection:

```bash
uv run python scripts/list_tables.py projects/customer_churn --connection at_ds_toolkit
```

It reads the project settings and connects as the submit command does, so it prints the session check's four lines first (see [The session check](#the-session-check)). Then it prints the tables of the project's schema, in name order, in three groups, each headed by how many it holds, and ends with the statements that would drop the project's tables:

```text
Tables of AT_DS_TOOLKIT.PIPELINE the pipeline wrote, by their table stamp (3):
CUSTOMER_CHURN: the pull stage, settings file pull.yaml, written 2026-12-18T14:05:09+00:00, 4,978 rows, not a subset, read by 0 runs.
CUSTOMER_CHURN_FEATURES_V1: the features stage, settings file features.yaml, written 2026-12-18T14:20:41+00:00, 4,978 rows, not a subset, read by 11 runs.
CUSTOMER_CHURN_RAW: the load stage, settings file data/customer_churn.csv, written 2026-12-01T09:30:00+00:00, 5,000 rows, not a subset, read by 0 runs.
Tables of AT_DS_TOOLKIT.PIPELINE with the table stamp of another project, not counted here (0):
Tables of AT_DS_TOOLKIT.PIPELINE with no table stamp (1):
NOTES_BY_HAND: created 2026-12-02T10:00:00+00:00, 12 rows.
The statements that would drop the tables the pipeline wrote for CUSTOMER_CHURN, to run by hand:
DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN;
DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1;
DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW;
```

The demo csv, `CUSTOMER_CHURN_RAW`, is among the tables the pipeline wrote, as the lines of step 2 of [Run the demo project as jobs](#run-the-demo-project-as-jobs) give it a table stamp of the stage `load`; drop it only when you mean to load it again.

- **The tables the pipeline wrote** are those whose table stamp names the project, its `snowflake_experiment` (see [The table stamp](#the-table-stamp)). Each line gives the table's name, the stage and settings file its stamp names, the time its stamp says it was written, its rows, as Snowflake counts them, whether it is a subset, a pull with `limit_rows` or a features table made from one (see [Row limits](pull.md#row-limits)), and how many runs of the project's Snowflake experiment read it: the runs whose `table` setting names it, finished or failed. A pull's table is read by the features stage, not by a run, so it shows 0. A features table read from a subset says it is one, as its stamp carries the pull's `limit_rows`.
- **A table with another project's stamp** is listed apart, with that project, and gets no `DROP` statement: its runs are in another Snowflake experiment, so the count of runs that read it would say nothing. Run the command on that project's folder to see it.
- **A table with no stamp**, such as a source table or a table made by hand, is listed apart, with the time Snowflake says it was created and its rows. The pipeline did not write it and gives no `DROP` statement for it.
- **A temporary table** is never listed: it has no stamp, and it is gone when its job's session ends (see [`keep_rows`](#keep_rows-whether-the-tables-remain)). A view is not listed either.
- **The `DROP TABLE` statements**, one per table the project wrote, name it in full, as `DATABASE.SCHEMA.TABLE`; a name that is not a plain upper-case name is in double quotes, so the statement names that table and no other. Copy the ones you mean and run them by hand, in Snowsight. A transient table, once dropped, cannot be brought back, only pulled again; the runs that read it keep their records, but cannot be repeated on its rows.

**It changes nothing in Snowflake.** Past the session check's own statements, `USE SECONDARY ROLES NONE` and the schema it works in, it sends only statements that read: one query of the project database's own `information_schema.tables`, for the schema's base tables with their comments, creation times and row counts (`snowflake.read_schema_tables`), and the runs' settings with `SHOW EXPERIMENTS` and `SHOW RUN PARAMETERS` (`snowflake.show_run_settings`). It does not read them with `read_run_settings`, as the comparison table does, because snowflake-ml-python creates the Snowflake experiment when it is missing; a project with no Snowflake experiment yet has no run, and none is created. The toolkit itself never drops a table ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)).

The lines are a plain function, `table_list_lines` in `src/at_ds_toolkit/pipeline/table_list.py`, tested on hand-built table rows and runs in `tests/pipeline/test_table_list.py`, with no connection; the command is tested in `tests/test_list_tables.py` against the stand-in session, which keeps every statement sent, so a statement that is not a `select` or a `SHOW` fails it.

## Removing what the jobs create

`list_tables` (see [List the tables the pipeline wrote](#list-the-tables-the-pipeline-wrote)) prints the `DROP TABLE` statements for the tables the pipeline wrote. In the project's database and schema:

```sql
DROP EXPERIMENT CUSTOMER_CHURN;         -- the Snowflake experiment, with its runs and their files
DROP STAGE CUSTOMER_CHURN_JOBS;         -- the Snowflake stage the jobs' code was uploaded to
DROP TABLE CUSTOMER_CHURN_RAW;          -- the demo csv, loaded once in step 2
DROP TABLE CUSTOMER_CHURN;              -- the table the pull writes
DROP TABLE CUSTOMER_CHURN_FEATURES_V1;  -- the table the features stage writes
SHOW SERVICES LIKE 'PIPELINE_%';        -- the jobs, PIPELINE_PULL_..., PIPELINE_EXPERIMENT_... and the others
DROP SERVICE PIPELINE_EXPERIMENT_...;   -- each job by the name shown, which ends with a suffix Snowflake added
```

## What the owner proves by running it

The proving job proved each kind of call. These were not proved by it, and the steps above prove them:

- That `end_run(status="FAILED")` marks a run failed: the proving job only ended runs as finished.
- That a metric name with a dot in it, such as `precision_at_0.5_validation`, can be logged: the proving job logged a setting with a dot in its name, and metrics without one.
- That a job's directory built in a temporary folder, the job entry beside the project folder as `project/`, imports and reads as the proving job's folder did; the job entry finds the project folder beside itself.
- That the demo table, read back with the dtypes Snowflake gives (fact 2 read a small integer back as `int8`), passes the experiment's checks and gives the metrics it gives in the tests.
- That `session.sql(...).to_pandas()` runs the pull's SQL file, its comment lines included, and gives the columns their lower-case names: step 3. The proving job read a table with `session.table`, never ran SQL.
- That `table_exists`, a count of the project database's own `information_schema.tables`, as `AT_DS_TOOLKIT.information_schema.tables`, with the schema and the name bound as parameters, finds a table `write_table` wrote and no other: steps 3 and 6, where a second pull stops and the first does not.
- That `read_table`, which names the table as its database, schema and name (`session.table([database, schema, name])`), and `write_table`, which passes the database and schema to `write_pandas`, read and write the table in the project's database and schema: steps 2 to 4.
- The table stamp (see [The table stamp](#the-table-stamp)), from step 2 on. Not yet proven in the account:
  - that the role may set a comment on a table it wrote, with `ALTER TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN SET COMMENT = '...'`, its quotes doubled and its backslashes doubled: check the comment in Snowsight after step 3;
  - that `select comment from AT_DS_TOOLKIT.information_schema.tables`, with the schema and the name bound as parameters, gives the comment back as it was set, so a second pull with `overwrite: true` replaces its own table, and a pull that names another settings file's table is refused;
  - that `write_pandas` with `overwrite=True` replaces a table that exists; the stamp is set again after every write, whether or not the old comment survives it.
- `keep_rows` (see [`keep_rows`](#keep_rows-whether-the-tables-remain)). Not yet proven in the account:
  - that `write_pandas` with `table_type="transient"` writes a transient table, which Snowsight and `SHOW TABLES` show as `TRANSIENT`, and that the table stamp is set on it as on a permanent table;
  - that `write_pandas` with `table_type="temporary"` writes a temporary table that the next stage of the same job reads, and that the experiment, and Snowflake's tuner, read it too;
  - that the temporary tables are gone once the job has ended, with no script dropping them: the job's log and the account's query history show no `DROP` the pipeline sent for them;
  - that a kept table replaced by a later job cannot be read back a day after, as a transient table has no Fail-safe copy: replace one, wait a day, and try to read the old rows;
  - that an end-to-end run under `keep_rows: none` leaves no table in the project's schema, and its experiments' runs are logged;
  - that such a job leaves no row anywhere else: the job's files on the Snowflake stage are only the project's `.sql`, `.py`, `.yaml` and `.yml` files, the toolkit and the job's own result file, and none holds a row; the run's files hold none either. Note what the job's result file holds, and, for a tuned experiment, anything Snowflake's tuner wrote;
  - that `information_schema.tables` counts a temporary table of the job's session, so the features stage's check of its own table finds the pull's temporary table as Snowflake does.
- Row limits (see [Row limits](pull.md#row-limits)). Not yet proven in the account:
  - that Snowflake runs a pull's SQL wrapped as `select * from ( ... ) limit N`, with the SQL on lines of its own (`limited_sql`), a SQL that starts with `with` among them, and one whose last line is a `--` comment;
  - that a pull with `limit_rows: 1000` writes a table of 1,000 rows, its log says they are a subset, and its table stamp records `"limit_rows": 1000`, as does the stamp of the features table made from it;
  - that a pull with `max_rows` below what its SQL returns stops with one line, and writes no table.
- The approval prompt (see [The approval prompt](#the-approval-prompt)), from step 3 on. Not yet proven in the account: that `select row_count from AT_DS_TOOLKIT.information_schema.tables`, with the schema and the name bound as parameters, gives a table's rows as `write_table` left them: submit the pull of step 3 again and check that the prompt gives the rows its first job's log gave.
- The session check, in the submit command and in a job: step 3 and every job after it. Not yet proven in the account:
  - which role a job's session has: the check expects the role the submit command's session has, as the job is submitted with that session;
  - which secondary roles a job's session has, and that `USE SECONDARY ROLES NONE` switches them off, inside a job and on the user's machine;
  - that `CURRENT_SECONDARY_ROLES()` gives JSON whose `roles` is empty text when no secondary role is active, as the check reads it;
  - that a job's session starts in the database and schema the job was submitted to, as the job no longer moves to them: a job whose log shows another, or none, stops at its first lines.
- That the demo csv's rows, written as `CUSTOMER_CHURN_RAW` and read back by the pull's SQL, leave 4,978 rows after the treatment functions, as in the tests; `plan`'s empty text, which `mark_sentinels_missing` makes missing, must come back as empty text and not as missing.
- That Snowflake's tuner runs a trial that closes over the experiment's rows and its fit, functions of the toolkit, as the proving job's trials closed over made-up rows and a function of its own script. The first tuned job showed it does not, as it was: each trial runs in a Ray worker process, Ray pickles the trial's function to send it there, a function of the toolkit is pickled by the name of its module, and the worker cannot import the toolkit, which the job imports from a zip file in its own process only. Every trial failed with `No module named 'at_ds_toolkit'`. The proving job's trial function was in its own script, which is pickled whole, so it never showed this. `snowflake.tuner` now has Ray pickle the toolkit whole into each trial (`pickle_toolkit_by_value`), as `tests/pipeline/test_snowflake_tuner.py` shows with a worker process that cannot import the toolkit; a tuned job, with `random` and with `bayes`, proves it.
- That a trial may report its hyperparameters, a plain dict, as its model: the tuner requires a model from each trial (see [the proving job](proving-job.md#what-was-checked-and-what-was-not)), and the pipeline makes the final fit itself, so it reports no fitted model.
- That `tune.randint(low, high)` leaves out `high`, as Snowflake's docs say, so a range of two integers is passed with its high one higher: the proving job drew `num_leaves` from `randint(4, 32)`, which does not show it.
- That the runs of a Snowflake experiment read back inside a job, as `--skip-finished` reads them: the proving job never read runs. It uses the comparison table's calls (see [the comparison table's list](comparison.md#what-the-owner-proves-by-running-it)): `snowflake.read_run_settings`, from `list_params()`, a column per setting with `settings_hash` among them; then `snowflake.read_run_statuses`, from `SHOW RUNS IN EXPERIMENT`, whose `metadata` column holds each run's status as JSON. Each first sets the Snowflake experiment, which creates it when it is missing, because `SHOW RUNS` fails on one that does not exist. Prove that a run ended with `end_run()` reads back as `FINISHED`, one ended with `end_run(status="FAILED")` as `FAILED`, and that `settings_hash` reads back as the text logged, by running a batch job twice as above.
- That a batch job's runs are logged as each experiment ends: cancel a batch job part-way and check that the runs of the experiments that ended are there.
- `list_tables` (see [List the tables the pipeline wrote](#list-the-tables-the-pipeline-wrote)). Not yet proven in the account: that `select table_name, comment, created, row_count from AT_DS_TOOLKIT.information_schema.tables`, with the schema bound as a parameter and `table_type = 'BASE TABLE'`, gives each kept table, a transient one among them, with its comment as it was set; that `SHOW EXPERIMENTS LIKE 'CUSTOMER_CHURN' IN SCHEMA AT_DS_TOOLKIT.PIPELINE` gives the Snowflake experiment in its `name` column, and no row before the first experiment is logged; and that `SHOW RUN PARAMETERS IN EXPERIMENT AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN` gives each setting of each run in its `run_name`, `name` and `value` columns, as snowflake-ml-python reads them. Run it after the steps above and check that each table the jobs wrote is listed with the rows their logs gave, that `CUSTOMER_CHURN_FEATURES_V1` is read by as many runs as the experiments submitted, that a table made by hand is listed apart, with no table stamp, and, in Snowsight's query history, that it sent nothing but those statements and the session check's. Then copy one of its `DROP TABLE` statements into Snowsight, run it, and check that the table is gone.
