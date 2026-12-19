# The features stage

The features stage reads a table, applies the feature functions its settings file lists, in order, and writes the result as a table under the name the settings give. Adding a feature a week later is one function in the project's `functions.py` and one line in the settings file. An experiment then names the table it wrote.

```python
settings = pipeline.read_settings("projects/customer_churn/features.yaml")
featured_df = pipeline.run_features(settings, pulled_df, "projects/customer_churn")
```

`run_features(settings, df, project_folder)` takes the features settings (a plain dict), the table they name to read as a pandas DataFrame, and the project folder, and returns the table with its features. It imports no Snowflake. Reading and writing the tables belong to the Snowflake module and the job entry, which run the stage as a Snowflake job (see [Running a stage as a Snowflake job](jobs.md)); in a notebook, hand `run_features` the table yourself. Every setting it reads is on [the settings page](settings.md#features-settings).

## The rule: the features stage never fits anything

**A feature function never learns anything from the data** ([ADR 0006](../adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md)): no median, no WoE, no scaling, no bucket edges, no model. The features stage runs on the whole table, before any row is assigned to its row set, so anything it learned would be learned from the validation and test rows too, and would leak them into every experiment run on its table. Anything learned from data is a treatment step of the experiment, learned from the training rows only.

**Where a feature that needs no fitting is computed follows its cost.** A costly feature that needs no fitting, such as a rolling feature (each customer's count of support calls in the 90 days before a date), belongs here: it is computed once and saved in the table, not once per experiment. A light one, such as the ratio of two columns, may be computed here too.

## What it does, in order

1. **Checks the settings** with `check_features_settings`. An unknown setting or a missing setting stops the stage with one line that names it, before any function is applied: a ValueError, or a TypeError for a value of the wrong type.
2. **Looks up each feature function by name** in the project's one Python file, `functions.py` in the project folder. Every name is looked up before the first function is applied, so a name that is not a function of the file stops the stage with one line that names it, and nothing is applied.
3. **Applies the functions in the order the settings list them**, each to what the one before it returned, and prints a line for each with the rows and columns it was given and returned. A function that returns something other than a DataFrame stops the stage with one line that names it.

As a job, the rule for its table is the pull's: the stage writes its table with a **table stamp**, and a table that exists is replaced only when its table stamp names this features settings file and the settings say `overwrite: true` (see [The table stamp](jobs.md#the-table-stamp)). Otherwise the stage stops with one line naming the table and the reason, and it checks this before it reads its table. Its settings check refuses a `write_table` that is its own `read_table`, as the stage would replace the table it reads. A new set of features is best given a new table name, such as `CUSTOMER_CHURN_FEATURES_V2`, so that the experiments run on the old one can still be repeated.

Its table is of the kind the project's `keep_rows` gives, as the pull's is ([ADR 0009](../adr/0009-rows-rest-only-in-tables-a-settings-file-names.md), see [`keep_rows`](jobs.md#keep_rows-whether-the-tables-remain)). Under `tables` it is kept, as a **transient table**: it lasts until it is dropped, and once it is dropped or replaced its rows are gone within a day and cannot be brought back, only made again by running the stage on its table, or by pulling again. Under `temporary_tables` it is a temporary table, with no table stamp, which Snowflake removes when the job's session ends; the stage then reads the pull's temporary table of the same job, runs only as the second stage of an end-to-end run, and is refused with one line when submitted alone. Under `none` it reads and writes no table: it is given the rows the pull hands on, in the job's memory, and hands its own rows on to the experiments, again only as the second stage of an end-to-end run.

## Feature functions

A feature function is a plain function of the project's `functions.py` that takes a DataFrame and returns a DataFrame with one or more columns added. Like a treatment function of [the pull](pull.md#treatment-functions), it can be read, tested and called in a notebook on a sample, and it should return a new DataFrame rather than change the one given.

The file may import only `pandas`, `numpy`, `re`, `math` and `datetime`, and may not use `open`, `eval`, `exec`, `__import__`, `print` and a few names more, called or not: see [what a project's functions may import and call](pull.md#what-a-projects-functions-may-import-and-call).

## The demo project

The demo project's features stage, `projects/customer_churn/features.yaml`, reads `CUSTOMER_CHURN`, the table its pull writes, names two feature functions and writes `CUSTOMER_CHURN_FEATURES_V1`, the table its base experiment names:

- `add_channel_and_offer`: the channel and the offer as one level, such as `web, discount`. Churn in the demo data follows the two together and hardly either alone.
- `add_days_to_last_update`: the days from signing up to the last update, missing for a customer never updated.

Each row's features come from that row's own values, so nothing is fitted; a test holds that the features of a sample of rows are the same whether the stage is given the sample or the whole table.
