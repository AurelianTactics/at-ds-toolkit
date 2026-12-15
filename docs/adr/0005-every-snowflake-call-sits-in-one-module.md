# Built for Snowflake first, with every Snowflake call in one module

The training pipeline first runs as Snowflake ML Jobs, so it is built for Snowflake and not for a neutral layout: datasets are Snowflake tables, an experiment is logged as a run of a Snowflake experiment, tuning uses Snowflake's tuner, and the register stage uses the Snowflake Model Registry. Every one of those calls sits in one module of plain functions, and no other module imports Snowflake: the rest take and return DataFrames and local paths. We chose this over plain files on a Snowflake stage (portable, but no way was found to mount a Snowflake stage in a job, and tables bring access control) and over a storage layer with two back ends (a second path to write and test, for a move that may never come). Leaving Snowflake then means rewriting that one module.

## Consequences

- CI tests every module but the Snowflake one, on the demo data, with no connection. The Snowflake module is tested by a proving job run by hand in the account.
- An experiment writes its record to a folder on the job's disk, which is gone when the job ends. The lasting copy is that folder logged to the experiment's run in the Snowflake experiment.
- A table is written under the name its settings file gives and is not overwritten unless the settings say `overwrite: true`. An experiment writes no table.
- A run of a Snowflake experiment cannot take the name of a finished run, so each run is named by its settings file and its start time.
- Snowflake's tuner ships only in the runtime image, so outside Snowflake a plain random search with the same inputs and outputs stands in for it.
- Every job names its runtime, so that it never moves to a newer runtime on its own ([ADR 0002](0002-pin-to-snowflake-container-runtime.md)).
