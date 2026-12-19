# The pull stage

The pull stage takes a project's data from where it lives into one table, with its basic treatment done: it runs the project's SQL, applies the treatment functions its settings file lists, in order, drops the PII columns its settings name, and writes the result as a table under the name the settings give. It is the first stage of a project and of a refresh.

```python
settings = pipeline.read_settings("projects/customer_churn/pull.yaml")
pulled_df = pipeline.run_pull(settings, data_df, "projects/customer_churn")
```

`run_pull(settings, df, project_folder)` takes the pull's settings (a plain dict), the rows the pull's SQL returned as a pandas DataFrame, and the project folder, and returns the treated rows, without their PII columns. It imports no Snowflake. Running the SQL and writing the table belong to the Snowflake module and the job entry, which run the pull as a Snowflake job (see [Running a stage as a Snowflake job](jobs.md)); in a notebook, hand `run_pull` the rows yourself, as the tests hand it the demo csv. Every setting it reads is on [the settings page](settings.md#pull-settings).

## What it does, in order

1. **Checks the settings** with `check_pull_settings`. An unknown setting or a missing setting stops the pull with one line that names it, before any function is applied: a ValueError, or a TypeError for a value of the wrong type, such as `overwrite: "no"`.
2. **Looks up each treatment function by name** in the project's one Python file, `functions.py` in the project folder. Every name is looked up before the first function is applied, so a name that is not a function of the file stops the pull with one line that names it, and nothing is applied.
3. **Applies the functions in the order the settings list them**, each to what the one before it returned, and prints a line for each with the rows and columns it was given and returned. A function that returns something other than a DataFrame stops the pull with one line that names it.
4. **Drops the PII columns** that `pii_columns` names, after checking that the treated rows have every column `pii_columns` and `not_pii` name.
5. **Stops on any other column that looks like PII** and that `not_pii` does not name (see [PII columns](#pii-columns)).

As a job, the pull writes its table with a **table stamp**, a note that says which project, stage and settings file wrote it, and a table that exists is replaced only when its table stamp names this pull's settings file and the settings say `overwrite: true` (see [The table stamp](jobs.md#the-table-stamp)). Otherwise the pull stops with one line naming the table and the reason, so data that other experiments ran on is never silently replaced, a table another settings file wrote is never replaced, and a table with no stamp, such as a source table, never is ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). It checks this before it runs its SQL, so no time is spent on a pull that cannot be written.

What kind of table it writes is the project's `keep_rows` ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md), see [`keep_rows`](jobs.md#keep_rows-whether-the-tables-remain)). Under `tables` the table is kept, as a **transient table**: it lasts until it is dropped, as any table does, and once it is dropped or replaced its rows are gone within a day and cannot be brought back, only pulled again. Under `temporary_tables` it is a temporary table, with no table stamp, which Snowflake removes when the job's session ends; the pull then runs only as the first stage of an end-to-end run, and a pull submitted alone is refused with one line that says to submit an end-to-end run. A `write_table` that names a table that already exists is refused under `temporary_tables`, as the temporary table would hide it for the job's session. Under `none` the pull writes no table: it runs only as the first stage of an end-to-end run and hands its rows to the features stage in the job's memory; its `write_table` stays in its settings, checked against the features stage's `read_table`.

## Row limits

Every pull has a required `max_rows` and may have a `limit_rows` (see [Pull settings](settings.md#max_rows)), so a pull never brings back more rows than you chose. As a job, the pull holds its SQL to the SQL rule as written, then wraps it as a subquery with a limit (`limited_sql` in `job_rules.py`) and runs that:

```sql
select * from (
select *
from AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW
) limit 10001
```

- **Without `limit_rows`**, the limit is `max_rows + 1`. When the extra row comes back, the SQL returned more than `max_rows`, and the pull stops with one line giving the limit, before any treatment function runs and before anything is written (`check_row_count`). It stops rather than cut the rows, so a model is never trained on an arbitrary part of what the SQL returns without your knowing:

  ```text
  The pull's SQL returned more than its max_rows, 10,000 rows, so the pull stopped and wrote nothing: narrow the SQL, or raise max_rows.
  ```

- **With `limit_rows`**, the limit is `limit_rows`, which is never above `max_rows`. The rows are a subset for a try with the same SQL file: whichever rows Snowflake returned first, not a random sample, so they need not be like the whole. The table's table stamp records `limit_rows`, so a run trained on a subset can be told from one trained on the full pull (see [The table stamp](jobs.md#the-table-stamp)).

Every pull prints its row count against `max_rows`, and a subset says it is one (`row_count_line`):

```text
The pull's SQL returned 5,000 rows, of its max_rows 10,000.
The pull's SQL returned 100 rows, of its max_rows 10,000: a subset, by its limit_rows 100, of whichever rows Snowflake returned first, not a random sample.
```

`run_pull` itself applies no limit: in a notebook, you hand it the rows.

## PII columns

A **PII column** is a column whose values could identify a person, such as a name, an email, a phone number or a date of birth. Only the user decides that a column is one, so a pull's settings name two lists, both required and both lists of column names that may be empty (see [the settings page](settings.md#pii_columns)):

- **`pii_columns`**, the pull's PII columns. Each is dropped after the treatment functions, so a treatment function can still read one, such as an age from a date of birth, and before the rows are written or handed to the features stage, so it never reaches a table.
- **`not_pii`**, the columns that look like PII and are not.

After dropping `pii_columns`, the pull runs the pandas EDA package's test of names and values on every column left, the test `screen_pii` uses to suggest columns: a column looks like PII when its name contains a word such as `name`, `email`, `phone`, `dob` or `address`, or has `ip` as a whole word, or, for a text column, when more than half of its first 1,000 values are emails, SSNs or phone numbers. Any such column that `not_pii` does not name stops the pull, before anything is written, with one line that names each column and what made it look like PII, and quotes no value:

```text
These columns look like PII and are in neither pii_columns nor not_pii: contact (values look like emails). Add each to pii_columns, to drop it, or to not_pii.
```

A name in either list that the treated rows do not have stops the pull too, with one line that names it, so a misspelt name never leaves a PII column in:

```text
Setting 'pii_columns' names a column the rows do not have: 'emial'.
```

Both lists are checked against the rows after the treatment functions, not the rows the SQL returned. So a column that a treatment function drops itself is not listed in either: naming it stops the pull, as the treated rows do not have it.

The pipeline masks nothing and makes no stand-in for a PII value: a PII column is dropped, or the pull stops ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md)). The test is a guide, not a guarantee: a PII column whose name and values it does not recognise, such as free text holding a name, passes it, so read the columns of a new pull yourself.

## The SQL rule

A pull is one select. Its SQL file must pass the SQL rule, a job rule (see [Job rules](jobs.md#job-rules)) read with sqlparse, in `check_sql` of `src/at_ds_toolkit/pipeline/job_rules.py`. The rule is a list of what is allowed:

- **One statement, with no semicolon**, not even a closing one, whose first word is `select` or `with`. A comment before it is allowed.
- **No `#`**, outside single-quoted text and `--` and `/* */` comments: sqlparse may read `#` as the start of a comment, and Snowflake does not, so a word after it could be hidden from the rule. Snowflake's own `//` comment is read by the rule as code: the words after it are checked, so it refuses more, never less.
- **None of these words**, in any case: `insert`, `update`, `delete`, `merge`, `drop`, `create`, `alter`, `truncate`, `grant`, `revoke`, `call`, `execute`, `copy`, `put`, `get`, `remove`, `use`, `set`, `begin`, `commit`, `undrop` and `into`.
- **No `system$` function, no `.nextval` and no `$$`**, so a select cannot call a system function, advance a sequence or hide code in `$$` text.
- **Every join has `on` or `using`**: no `cross join`, no `natural join` and no comma between tables, so a pull cannot multiply its rows by mistake. A comma anywhere in a `from` clause, outside parentheses, is refused: after the `from`, after an `on`'s condition or after a `using`, up to the `where`, `group by`, `having`, `qualify`, `order by`, `limit`, `union` or the like that ends the clause.
- **Every table is named in full**, as `DATABASE.SCHEMA.TABLE`, so what a pull reads never depends on the session's current database, **and is in the source database or the data science database**: its database must be the project's `source_database` or its `database` (see [Project settings](settings.md#source_database)), so a pull of DEVELOP cannot read PRODUCTION by a slip. A bare name, such as `CUSTOMERS`, and a two-part name, such as `SALES.CUSTOMERS`, are refused; a name the SQL's own `with` defines is not a table, so it passes bare where that `with` defines it: in the `with`'s later names and in its select, not inside its own definition, as in `with t as (select * from t)`, and not outside the subquery that holds the `with`. An unquoted name is read in upper case, as Snowflake reads it, so `develop.sales.customers` is in `DEVELOP`.
- **After each `from` and `join`, a table or a subquery the rule can read.** A table's name must be plain parts between dots: letters, digits, underscores and dollar signs. A table function, such as `table(flatten(...))`, `identifier(...)`, a stage, such as `@MY_STAGE`, or a part in double quotes is refused, as the rule cannot tell which table it reads: a pull the rule cannot read is a fault, not a pass. A `from` inside a function, as in `extract(year from signup_date)`, reads no table and is left alone.

The words and the texts are looked for outside comments and single-quoted text only: `where status = 'update'` and `-- drop the old rows` pass. A name in double quotes is a name, so it is code: `"SET"`, `"SYSTEM$WHITELIST"()` and `seq."NEXTVAL"` are refused. Each list is a constant of the module, and a test holds each as written, so an edit that shortens one fails.

The submit command runs the rule on the pull's SQL file before the job is submitted, with every other job rule, and the job entry runs it again, inside the job, just before the SQL is run. A refusal is one line that names the rule broken and the word at fault, after the pull's settings file:

```text
pull.yaml: The pull's SQL must not use the word 'drop', outside comments and single-quoted text: it could change something.
pull.yaml: The pull's SQL must give every join an on or a using, and its 'left join SALES.PUBLIC.ORDERS o' has none.
pull.yaml: The pull's SQL must name every table in full, as DATABASE.SCHEMA.TABLE, and it reads 'ORDERS'.
pull.yaml: The pull's SQL must read only tables in the source database, DEVELOP, or the data science database, AT_DS_TOOLKIT, and it reads 'PRODUCTION.SALES.ORDERS'.
```

`sql_tables(sql)`, in `job_rules.py`, returns the tables a pull's SQL reads, each as written, once, in the order of the SQL, leaving out the names its own `with` defines where it defines them; it is the list the rule checks.

The SQL rule is a second line, not the barrier: the role's grants are ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). Being a list of what is allowed, it refuses some harmless SQL, such as a column named `set` or `get`, or a join that is meant to pair every row; read such a column with `*`, or write the join with `on`. And it cannot see a side effect inside a function a select calls: a select that calls a function that changes something passes.

## Treatment functions

A treatment function is a plain function of the project's `functions.py` that takes a DataFrame and returns a DataFrame. It is treatment that needs nothing learned: dropping duplicate rows, making a sentinel missing, writing one level one way. Treatment that learns its values from data, such as filling a missing value with a median, is a treatment step of the experiment instead, learned from the training rows only ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)).

Because each is a plain function, it can be read, tested and called in a notebook on a sample:

```python
import importlib.util

spec = importlib.util.spec_from_file_location("functions", "projects/customer_churn/functions.py")
functions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(functions)
functions.tidy_referral_source(data_df.head(20))
```

Return a new DataFrame (`df.assign(...)`, `df[...]`, `df.drop_duplicates()`) rather than changing the one given, so the rows handed to the stage are left as they were.

### What a project's functions may import and call

A project's `functions.py` may import only `pandas`, `numpy`, `re`, `math` and `datetime`, by `import` or by `from`, wherever the import is written, inside a function too. It may not call `open`, `eval`, `exec`, `__import__` or `print`, so a project's functions cannot reach the session, write a file, run hidden code or print a value into the job's log. Nor may it use `getattr`, `setattr`, `globals`, `locals`, `vars`, `compile` or `__builtins__`, which reach a name by its text, or any name or attribute that starts and ends with `__`, such as `__class__`. Each of these names is refused wherever it is used, not only when it is called, so `write = open` is refused too. A method of the same name, such as `df.eval(...)`, is allowed.

This is a [job rule](jobs.md#job-rules): `check_project` reads the file with Python's `ast`, never importing it, and gives each refusal as one line with the line number and the name at fault, such as `functions.py: line 3: import of 'os' is refused: ...`. The two lists are `ALLOWED_IMPORTS` and `REFUSED_NAMES` in `job_rules.py`, and a test holds each as written. The file is still any Python, so the rule is a second line, not the barrier ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)).

## The demo project

The demo project's pull, `projects/customer_churn/pull.yaml`, names `pull.sql`, which reads every column of `AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW`, the demo csv loaded once as a table (see [Run the demo project as jobs](jobs.md#run-the-demo-project-as-jobs)), and four treatment functions:

- `drop_duplicate_rows`: drops the demo data's 10 repeated rows.
- `drop_reused_customer_ids`: drops the 12 rows of the 6 ids reused on different customers, so the key names one customer.
- `mark_sentinels_missing`: makes an `income` of -999 and a `plan` of `""` missing.
- `tidy_referral_source`: writes each referral source one way, so its 21 spellings become 5 levels.

Its `pii_columns` are `full_name`, `email`, `phone`, `dob` and `contact`, which holds emails; its `not_pii` is empty, as no other column of the demo data looks like PII. On the demo csv it leaves 4,978 of the 5,000 rows and 21 of the 26 columns, and writes `CUSTOMER_CHURN`, the table [the features stage](features.md) reads.
