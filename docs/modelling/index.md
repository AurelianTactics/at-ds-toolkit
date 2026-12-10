# Modelling

Quick models of a single tabular dataset against a binary target: small models fitted to describe the data, then thrown away, not kept to make predictions. They answer what the EDA target functions, which look at one feature at a time, leave open. Modelling is one pandas-only package:

- `at_ds_toolkit.modelling` for pandas DataFrames

What each function shows and returns: [the function catalogue](functions/index.md).

How to read what a function shows (what it is, what to look for, how it can mislead, where to read more): [the reading guide](guide/index.md).

## Rules

- **pandas only** ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)): the mirror rule covers EDA only, and other areas default to pandas only. There is no polars version and no parity test. A quick model fits on a sample that pandas holds easily, and scikit-learn takes pandas DataFrames, so a polars version would add a second copy to check and nothing to read. The polars EDA notebooks pass these functions a pandas sample.
- **The same rules as the pandas EDA package.** The modelling functions reuse the pandas EDA package's private helpers (`src/at_ds_toolkit/eda/pandas_eda/_helpers.py`) for the target rules, the level rules, display form and showing a table whole (`_show_whole`, the one helper every displayed table goes through), so a target, a level and a shown table mean the same in both areas. Nothing is copied.
- **The functions take the rows they are given and do not sample.** In the polars notebooks the rows are sampled before, by the polars `quick_models_data`, which prints "(sample of N of M rows)" when it samples.
- **Each function fits its models, shows and returns its table, and keeps nothing.**
- **Column kinds are never guessed here** ([ADR 0003](../adr/0003-column-kinds-are-guessed-in-one-place.md)): a column is treated by its dtype. The notebooks leave out the text, key and date columns before the quick models run, through the EDA function `quick_models_data`, which reads the kinds table of `guess_column_kinds` to leave out every guessed date column and makes no guess of its own, so that a key is never offered to a model as a feature; the masked PII columns are left out too when the `drop_pii_from_models` setting is True.
- **Pins move together only when Snowflake upgrades its runtime** ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)).

Use the vocabulary in [`GLOSSARY.md`](../../GLOSSARY.md). Keep each function short and plain, with a docstring that says what is shown and what is returned (see [`CLAUDE.md`](../../CLAUDE.md)).

## Adding a modelling function

Pick the topic module the function belongs to (see the layout below), here called `<topic>`.

1. Write it in the topic module, `src/at_ds_toolkit/modelling/<topic>.py`, reusing the pandas EDA package's helpers for targets, levels, display form and showing a table whole.
2. Add it to the package's `__all__`: import it from the topic module in `modelling/__init__.py`, and list it in `__all__`. A test fails if `__all__` misses a public function.
3. Test it in `tests/modelling/test_<topic>.py`, calling it through the package (`modelling.fn(...)`). Put the hand-built data, with the expected values worked out by hand beside it where a model allows, in `tests/data/<topic>.py`. A plain frame is built in the test that uses it, from a dict of the data module (`pd.DataFrame(SPLITS)`), and a frame that takes more is one function in the data module, named for the data, that returns the frame. Nothing is added to `tests/conftest.py`, which holds only what does something for many topics, such as reading the demo data. A model whose numbers cannot be worked out by hand is tested by what must be true of its result, and by giving the same table for the same data and seed.
4. Add a cell that calls it on `model_df` to the Quick models section of all four EDA notebooks in `notebooks/eda/` (in the blank notebooks, under `if target is not None:`), and a line for it in the section's first cell: in the blank notebooks, what its output shows and what to look for, written as the [blank notebooks' notes](../eda/index.md#layout) are. A test fails if a public function is missing from any of them. Use the notebook script, `scripts/nb.py`: `show --section "Quick models"` prints the section's cells with their ids, `add-cell` inserts the new cell after a named cell id (give it the same id in all four notebooks), and `run` runs the demo notebooks, saves nothing, and prints any cell that raised. See [the guardrails page](../guardrails.md#when-notebooks-are-run) for the commands and for when notebooks are run.
5. Add its docs: its entry in the [function catalogue](functions/index.md), on the topic page of its topic module, `docs/modelling/functions/<topic>.md`; its entry in the [reading guide](guide/index.md), on the guide page of the same name, `docs/modelling/guide/<topic>.md`; and a line for it, under its topic module, in each of the two indexes, `docs/modelling/functions/index.md` and `docs/modelling/guide/index.md`. A test fails if any of the four is missing.

A helper used by one topic module stays in that module.

## Layout

```
src/at_ds_toolkit/modelling/            modelling package, pandas only
    __init__.py                         imports the public functions, lists them in __all__
    quick_models.py                     topic module: quick models against a binary target

tests/modelling/test_<topic>.py         tests, one file per topic module
tests/modelling/test_public_functions.py  __all__ lists every public function
tests/data/<topic>.py                   hand-built test data with hand-worked expectations
tests/test_notebooks.py                 every public function is called in all four EDA notebooks, on model_df
tests/test_docs.py                      the same checks of the catalogue and the guide as for EDA

scripts/nb.py                           the notebook script: shows a notebook as text, adds a cell to
                                          notebooks, clears them, runs them without saving, and writes
                                          the demos as HTML (see docs/guardrails.md)

docs/modelling/index.md                 this page
docs/modelling/functions/index.md       the function catalogue: the shared rules, then one line per function
docs/modelling/functions/<topic>.md     one page per topic module: each function's signature and what it
                                          shows and returns
docs/modelling/guide/index.md           the reading guide: the four parts of an entry, then one line per function
docs/modelling/guide/<topic>.md         one page per topic module: how to read each function's result
```

The quick models run in the last section of the four EDA notebooks, "Quick models", after the text section (see the [EDA index](../eda/index.md#layout)). Its first code cell makes `model_df` with one call of the EDA function `quick_models_data` (see [its catalogue entry](../eda/functions/overview.md#quick_models_data)): `data_df`, which has no text columns, without its key and date columns, and without its PII columns when the `drop_pii_from_models` setting is True. In the polars notebooks it also takes a seeded sample of at most `max_rows` rows and returns it as a pandas DataFrame. The demo notebooks run on the customer-churn demo data (see [the EDA index](../eda/index.md#demo-data)). In the blank notebooks, with no target set, that cell prints one line and the section skips itself.
