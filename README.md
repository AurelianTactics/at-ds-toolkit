# at-ds-toolkit

A data science toolkit: plain Python modules of helper functions that you import into Jupyter notebooks, where the results are run and read, and a training pipeline whose code also runs as Snowflake jobs, from settings files. It has three areas:

- **EDA**: exploratory data analysis of a single tabular dataset, in two mirrored packages: `at_ds_toolkit.eda.pandas_eda` for pandas and `at_ds_toolkit.eda.polars_eda` for polars.
- **Modelling**: quick models that describe a dataset against its target, in one pandas-only package, `at_ds_toolkit.modelling`. The EDA notebooks end with them.
- **Training pipeline**: the stages that turn a table into a model to keep, in one pandas-only package, `at_ds_toolkit.pipeline`. Each stage (pull, features, experiment, register) runs by itself from its own yaml settings file, first as a Snowflake job; an experiment fits and evaluates one model against a binary target and writes its record. A demo project on the customer-churn demo data is in `projects/customer_churn/`. Its docs start at the [training pipeline index](docs/pipeline/index.md).

The rest of the documentation starts at the [documentation index](docs/index.md).

## Set up this repo

You need [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

This creates the in-repo environment in `.venv/` from `pyproject.toml` and `uv.lock`, with the toolkit installed in editable mode plus the development tools (pytest, pytest-xdist, pytest-cov, ruff and Jupyter Notebook). Python 3.12 is required (pinned to match Snowflake Container Runtime 3.1; see `docs/adr/0002-pin-to-snowflake-container-runtime.md`).

Launch Jupyter from the repo's environment:

```bash
uv run jupyter notebook
```

## Run the tests

```bash
uv run pytest -n auto
```

This runs the full suite on all cores. A single test file runs faster serially, the default: `uv run pytest tests/pandas_eda/test_overview.py`.

The linter, the formatter and the pre-commit hook are on the [guardrails page](docs/guardrails.md), and the command that measures the test coverage on the [coverage page](docs/coverage.md).

## Use the toolkit from a new notebook project

Create the project and add the toolkit as an editable install, pointing at your copy of this repo (here it sits next to the new project):

```bash
uv init my-analysis
cd my-analysis
uv add --editable ../at-ds-toolkit
uv add --dev notebook
uv run jupyter notebook
```

Editable means the project uses the toolkit's source files directly, so edits to the toolkit show up without reinstalling.

In the notebook, enable autoreload in the first cell so toolkit edits apply without restarting the kernel:

```python
%load_ext autoreload
%autoreload 2
```

Then import one of the EDA packages under a short alias:

```python
from at_ds_toolkit.eda import pandas_eda as eda   # or: polars_eda as eda

eda.overview(df)
```

Because the two packages share function names and arguments, switching a notebook between pandas and polars means changing only the import line.

The quick models take a pandas DataFrame, whichever EDA package you use; the EDA function `quick_models_data` makes it, and the polars version returns a pandas sample:

```python
from at_ds_toolkit import modelling

modelling.quick_importance(model_df, target)
```

The modelling docs start at the [modelling index](docs/modelling/index.md).

## Run the training pipeline

The training pipeline's stage functions run in a notebook or a test on a pandas DataFrame, with no Snowflake. To run the demo project's pull, features stage and one experiment on the demo csv, from the repo root:

```python
import pandas as pd
from at_ds_toolkit import pipeline

data_df = pd.read_csv("data/customer_churn.csv", converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])
project = "projects/customer_churn"
pulled_df = pipeline.run_pull(pipeline.read_settings(f"{project}/pull.yaml"), data_df, project)
featured_df = pipeline.run_features(pipeline.read_settings(f"{project}/features.yaml"), pulled_df, project)
settings = pipeline.resolve_experiment_settings(f"{project}/experiments/drop_income.yaml")
metrics = pipeline.run_experiment(settings, featured_df, "records/drop_income")
```

The experiment writes its record to `records/drop_income/`. To run a stage as a job in your Snowflake account, with the submit command, see [running a stage as a Snowflake job](docs/pipeline/jobs.md). Every setting of a settings file is on the [settings page](docs/pipeline/settings.md).
