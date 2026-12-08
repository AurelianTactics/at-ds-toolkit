# at-ds-toolkit

A data science toolkit: plain Python modules of helper functions that you import into Jupyter notebooks, where the results are run and read. The first area is exploratory data analysis (EDA) of a single tabular dataset, in two mirrored packages: `at_ds_toolkit.eda.pandas_eda` for pandas and `at_ds_toolkit.eda.polars_eda` for polars.

The rest of the documentation starts at the [documentation index](docs/index.md).

## Set up this repo

You need [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

This creates the in-repo environment in `.venv/` from `pyproject.toml` and `uv.lock`, with the toolkit installed in editable mode plus the development tools (pytest, pytest-xdist, ruff and Jupyter Notebook). Python 3.12 is required (pinned to match Snowflake Container Runtime 3.0; see `docs/adr/0002-pin-to-snowflake-container-runtime.md`).

Launch Jupyter from the repo's environment:

```bash
uv run jupyter notebook
```

## Run the tests

```bash
uv run pytest -n auto
```

This runs the full suite on all cores. A single test file runs faster serially, the default: `uv run pytest tests/pandas_eda/test_overview.py`.

The linter, the formatter and the pre-commit hook are on the [guardrails page](docs/guardrails.md).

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
