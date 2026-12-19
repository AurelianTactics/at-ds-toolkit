# Documentation index

Start here, then read only the part your task needs.

## Areas of the toolkit

- **EDA**: exploratory data analysis of a single tabular dataset, in mirrored pandas and polars packages. See [`docs/eda/index.md`](eda/index.md).
- **Modelling**: quick models that describe a dataset against its target, in one pandas-only package; the EDA notebooks end with them. See [`docs/modelling/index.md`](modelling/index.md).
- **Training pipeline**: the stages that turn a table into a model to keep, run from settings files, first as jobs on Snowflake; one pandas-only package, with a demo project on the customer-churn demo data. See [`docs/pipeline/index.md`](pipeline/index.md): the layout of the package and of a project, and the rules of the area; [the pull stage](pipeline/pull.md), [the features stage](pipeline/features.md), [the experiment stage](pipeline/experiment.md), [the experiment batch](pipeline/batch.md), [the register stage](pipeline/register.md), [every setting](pipeline/settings.md), [running a stage as a Snowflake job](pipeline/jobs.md): the steps to run the demo project's pull, features stage, experiment and end-to-end run as jobs and what to look for in Snowsight, [the comparison table](pipeline/comparison.md): every run of a project's Snowflake experiment in one table, read from a notebook, [the metrics](pipeline/metrics.md): what each metric and each file that holds metrics is, what a good or bad value looks like and where to find it, [the toolkit as a copy in another repo](pipeline/copy-in-another-repo.md): what to do after the copy, and the steps and the instructions file for GitHub Copilot, [the role's grants](pipeline/grants.md): the SQL script and the page the user sends a tech team, who set up the role the pipeline runs as in an enterprise account, and [the proving job](pipeline/proving-job.md): what to set up, the one command that submits it to the user's Snowflake account, what a pass and a failure look like for each of the five facts it settles, and how to remove what it creates.

## Across the toolkit

- [`GLOSSARY.md`](../GLOSSARY.md): the vocabulary used in code, docstrings and docs.
- [Guardrails](guardrails.md): the commands to run before reporting work done, how an agent runs the tests and waits for the full suite, the pre-commit hook, the agent's hooks and the permission rule that keeps an agent from Snowflake and the rule files, what CI runs, why notebooks are committed without outputs and how to clear one, and when notebooks are run, including how to write the demo notebooks as HTML pages into the git-ignored `notebooks/eda/html/`.
- [Coverage](coverage.md): the command that measures the test coverage of the package, and its last measurement with its date. Coverage is a measurement, not a guardrail.
- [`docs/adr/`](adr/): decisions with lasting consequences.
  - [0001](adr/0001-mirrored-pandas-and-polars-packages.md): mirrored pandas and polars packages, no shared abstraction.
  - [0002](adr/0002-pin-to-snowflake-container-runtime.md): Python and packages pinned to the Snowflake Container Runtime.
  - [0003](adr/0003-column-kinds-are-guessed-in-one-place.md): column kinds are guessed in one place, and the caller overrules.
  - [0004](adr/0004-rows-are-assigned-to-row-sets-by-a-hash.md): the training pipeline assigns rows to their row set by a hash, not a seeded shuffle.
  - [0005](adr/0005-every-snowflake-call-sits-in-one-module.md): the training pipeline is built for Snowflake first, with every Snowflake call in one module.
  - [0006](adr/0006-fitted-treatment-is-plain-functions-inside-an-experiment.md): fitted treatment is plain learn and apply functions, fitted only inside an experiment.
  - [0007](adr/0007-resolved-settings-hold-every-default.md): the resolved settings hold every default, filled once after the check.
- [`docs/agents/`](agents/): how agents work in this repo.
  - [Issue tracker](agents/issue-tracker.md): issues and specs are GitHub issues, managed with `gh`.
  - [Triage labels](agents/triage-labels.md): the five triage labels.
  - [Domain docs](agents/domain.md): how to use the glossary and the ADRs.
