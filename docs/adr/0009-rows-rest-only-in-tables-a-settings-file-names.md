# Rows of real data rest only in tables a settings file names

Once the training pipeline reads real data, a copy of a row can be left in many places: a table, the record, a log, an error message, the Snowflake stage a job's code is uploaded to, the Model Registry. We decided that rows of real data rest in one kind of place only: a table of the data science database that a settings file names. One required project setting, `keep_rows`, says whether they rest at all: `tables` keeps the pull's and the features stage's tables, `temporary_tables` has Snowflake remove them when the job's session ends, and `none` passes the rows between stages in the job's memory. We chose this over cleaning up after each job, which a failed job never reaches, and over views of the source tables, which the role may not create and which would read the source again each time they are read.

The one exception: a notebook on the user's machine may read a kept table into memory, under the same role. Those rows are never saved to a file, and the notebook is never committed with outputs.

## Consequences

- With `temporary_tables` or `none` the stages cannot run as separate jobs, so only an end-to-end run is allowed, and it takes a folder of experiment settings files so that an experiment batch shares one pull.
- A kept table is a transient table. It lasts until it is dropped, as any table does; once dropped or replaced, its rows are gone within a day and cannot be brought back, only pulled again.
- What is learned from the rows may rest in the record: levels, medians, weights of evidence. So the key is never a feature or a segment, and neither is a PII column.
- A pull names its PII columns, which are dropped before anything is written, and the columns that look like PII and are not. Any other column that looks like PII stops the pull. The pipeline masks nothing.
- No error of the toolkit quotes a value. An error raised by a library inside a project's function may, and reaches the log and the record; hiding it would make a failed job too hard to fix.
- The Model Registry is given a signature built by hand and no rows.
- The submit command uploads only the project's `.sql`, `.py`, `.yaml` and `.yml` files, so a data file left in a project folder never reaches the Snowflake stage.
- A pull has a required `max_rows` and stops when its SQL returns more. An optional `limit_rows` takes a small subset for a try, and the table stamp says so.
- The toolkit lists the tables it wrote and prints the statements that would drop them; the user runs those by hand.

## As built

- `list_tables` reads the runs' settings with `SHOW EXPERIMENTS` and `SHOW RUN PARAMETERS` (`snowflake.show_run_settings`), not as the comparison table reads them (`read_run_settings`), which sends `CREATE EXPERIMENT IF NOT EXISTS`: a command that lists what is there changes nothing.
- Under `temporary_tables` a table is refused when any table of its name exists, not only a kept one: a temporary table would hide it for the job's session, whatever its stamp.
