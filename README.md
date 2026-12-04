# at-ds-toolkit

A data science toolkit: plain Python modules of helper functions that you import into Jupyter notebooks, where the results are run and read. The first area is exploratory data analysis (EDA) of a single tabular dataset.

EDA comes as two mirrored modules with the same function names and arguments:

- `at_ds_toolkit.eda.pandas_eda` for pandas DataFrames
- `at_ds_toolkit.eda.polars_eda` for polars DataFrames, for data too large for pandas

Every function is written twice, in plain pandas and in plain polars, so each can be read and checked by eye (see `docs/adr/0001-mirrored-pandas-and-polars-packages.md`). The vocabulary used in code and docs is defined in `GLOSSARY.md`.

## Functions

| Function | What it does |
| --- | --- |
| `overview(df)` | Prints the dataset's size, each column's dtype and non-missing count, memory use, and the number of duplicate rows. Returns nothing. |
| `missing_summary(df, na_values=None)` | Shows and returns one row per column with missing values (`n_missing`, `pct_missing`), worst first. `na_values` lists sentinels such as `[-999, ""]` to count as missing. |
| `numeric_summary(df, percentiles=None)` | Shows and returns one row per numeric column (integer or float): the `describe` statistics with the chosen percentiles (fractions, default `[0.25, 0.5, 0.75]`), plus `n_zeros` and `n_unique`. |
| `categorical_summary(df)` | Shows and returns one row per categorical column (string, category, boolean): `n_unique` distinct non-missing values, the most frequent value `top` (ties go to the value that sorts first as text, whatever the declared order of the categories) and `top_pct`, its percent of all rows. |
| `top_correlations(df, n=10)` | Shows and returns the `n` most strongly correlated pairs of numeric columns (`column_a`, `column_b`, `correlation`), strongest first by absolute value, each pair once. Pearson, from the rows where both values are present; constant columns and undefined pairs are left out. |
| `plot_correlation_heatmap(df)` | Draws the same correlations as a lower-triangle heatmap on a fixed -1 to 1 scale. Returns nothing. |
| `plot_numeric_distributions(df, columns=None)` | Draws a grid of histograms, one per numeric column (or the named `columns`), ignoring missing values. The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample, and the figure title says "sample of N of M rows". |
| `plot_categorical_distributions(df, columns=None, top_n=10)` | Draws a grid of bar plots, one per categorical column (or the named `columns`), with the counts of its `top_n` most frequent non-missing values. Counted on all rows in both modules. |
| `plot_numeric_by_target(df, target, columns=None)` | Draws one violin plot per numeric feature (or the named `columns`), split by the classes of `target`, whatever its dtype (a 0/1 integer target works). Shows and returns a table of each feature's `mean` and `median` per class. Rows with a missing target are left out. The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample ("sample of N of M rows" in the title), but the table is always computed on all rows. |

`notebooks/eda_demo.ipynb` runs every function from both modules on seaborn's Titanic dataset.

## Set up this repo

You need [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

This creates the in-repo environment in `.venv/` from `pyproject.toml` and `uv.lock`, with the toolkit installed in editable mode plus the development tools (pytest and Jupyter Notebook). Python 3.12 is required (pinned to match Snowflake Container Runtime 3.0; see `docs/adr/0002-pin-to-snowflake-container-runtime.md`).

Launch Jupyter from the repo's environment:

```bash
uv run jupyter notebook
```

Run the whole test suite:

```bash
uv run pytest
```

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

Then import one of the EDA modules under a short alias:

```python
from at_ds_toolkit.eda import pandas_eda as eda   # or: polars_eda as eda

eda.overview(df)
```

Because the two modules share function names and arguments, switching a notebook between pandas and polars means changing only the import line.

## Adding an EDA function

**pandas is the reference.** Where pandas and polars differ, make the polars version behave like pandas if that is simple.

1. Write it in `src/at_ds_toolkit/eda/pandas_eda.py`.
2. Write the mirror in `src/at_ds_toolkit/eda/polars_eda.py`, with the same name and arguments.
3. Test each on hand-built DataFrames that include edge cases (empty, all missing, constant, single row, mixed types). Plot functions get a smoke test only. Shared hand-built frames live in `tests/conftest.py`.
4. Add a parity test that feeds the same data to both modules.
5. Add a cell for it to `notebooks/eda_demo.ipynb`, and a row to the table of functions above.

Keep each function short and plain, with a docstring that says what is shown and what is returned (see `CLAUDE.md`).

## Layout

```
src/at_ds_toolkit/eda/pandas_eda.py   EDA functions for pandas
src/at_ds_toolkit/eda/polars_eda.py   the same functions for polars
tests/conftest.py                     shared hand-built DataFrames
tests/test_pandas_eda.py              tests for the pandas module
tests/test_polars_eda.py              tests for the polars module
notebooks/eda_demo.ipynb              demo on the Titanic dataset
docs/adr/                             decisions with lasting consequences
```
