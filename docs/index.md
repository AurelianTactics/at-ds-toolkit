# Documentation index

Start here, then read only the part your task needs.

## Areas of the toolkit

- **EDA**: exploratory data analysis of a single tabular dataset, in mirrored pandas and polars packages. See [`docs/eda/index.md`](eda/index.md).
- **Modelling**: quick models that describe a dataset against its target, in one pandas-only package; the EDA notebooks end with them. See [`docs/modelling/index.md`](modelling/index.md).

## Across the toolkit

- [`GLOSSARY.md`](../GLOSSARY.md): the vocabulary used in code, docstrings and docs.
- [Guardrails](guardrails.md): the commands to run before reporting work done, the pre-commit hook, what CI runs, why notebooks are committed without outputs and how to clear one, and when notebooks are run, including how to write the demo notebooks as HTML pages into the git-ignored `notebooks/eda/html/`.
- [Coverage](coverage.md): the command that measures the test coverage of the package, and its last measurement with its date. Coverage is a measurement, not a guardrail.
- [`docs/adr/`](adr/): decisions with lasting consequences.
  - [0001](adr/0001-mirrored-pandas-and-polars-packages.md): mirrored pandas and polars packages, no shared abstraction.
  - [0002](adr/0002-pin-to-snowflake-container-runtime.md): Python and packages pinned to the Snowflake Container Runtime.
  - [0003](adr/0003-column-kinds-are-guessed-in-one-place.md): column kinds are guessed in one place, and the caller overrules.
- [`docs/agents/`](agents/): how agents work in this repo.
  - [Issue tracker](agents/issue-tracker.md): issues and specs are GitHub issues, managed with `gh`.
  - [Triage labels](agents/triage-labels.md): the five triage labels.
  - [Domain docs](agents/domain.md): how to use the glossary and the ADRs.
