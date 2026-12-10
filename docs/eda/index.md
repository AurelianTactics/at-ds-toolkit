# EDA

Exploratory data analysis of a single tabular dataset. EDA comes as two mirrored packages with the same topic modules, function names and arguments:

- `at_ds_toolkit.eda.pandas_eda` for pandas DataFrames
- `at_ds_toolkit.eda.polars_eda` for polars DataFrames, for data too large for pandas

What each function shows and returns, and which topic module it lives in: [the function catalogue](functions/index.md).

How to read what a function shows (what it is, what to look for, how it can mislead, where to read more): [the reading guide](guide/index.md).

## Rules

- **pandas is the reference.** The owner knows pandas well and polars little, so the pandas version is the one that gets read and checked first.
- **Where pandas and polars differ, make the polars version behave like pandas** if that is simple (for example, NaN counts as missing).
- **The mirror rule** ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)): every EDA function is written twice, in plain pandas and in plain polars, with the same name and arguments, in the topic module of the same name. Parity tests, not shared code, keep the two in agreement. The rule covers EDA only; other areas default to pandas only.
- **polars summaries are returned as pandas DataFrames**, so results read the same whichever library is used. The two exceptions are `screen_pii` and `downcast`: their polars versions return a polars DataFrame, because they return the dataset itself, screened or downcast, to be passed to every other polars function ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)).
- **Some polars functions take `max_rows=100_000`**, their one extra argument ([ADR 0001](../adr/0001-mirrored-pandas-and-polars-packages.md)): `plot_numeric_distributions` and `plot_numeric_by_target` plot, `top_ngrams` and `top_tfidf` count, `nmf_topics` finds topics, and `quick_models_data` makes the quick models' data, from a seeded random sample of larger data, and say "(sample of N of M rows)". Every other polars function uses all rows.
- **Column kinds are guessed in one place, and the caller overrules** ([ADR 0003](../adr/0003-column-kinds-are-guessed-in-one-place.md)). Only `guess_column_kinds` guesses a column's kind (numeric, categorical, date, text or key), and the notebooks use its guess for the text columns, the key and the date columns unless the owner names them, through `settings_from_guess`: None means "use the guess", and a list, even an empty one, means "use exactly this". No other function guesses: `settings_from_guess` applies a guess and makes none, `quick_models_data` reads the kinds table to leave out every guessed date column, as well as every date column of the setting, and makes no guess of its own, and each other function takes its columns as arguments and treats a column by its dtype. Every function of the `text` topic module takes the text columns in `columns`, and a named column that is not in the data, or does not hold strings, raises a ValueError. To anything else a text column is a categorical column, so the notebooks leave the text columns out of every other section. A guess never changes the data, PII columns are never guessed (the owner names them for `screen_pii`), and a key of several columns is never guessed.
- **Pins move together only when Snowflake upgrades its runtime**, with the test suite re-run on the new versions ([ADR 0002](../adr/0002-pin-to-snowflake-container-runtime.md)).

Use the vocabulary in [`GLOSSARY.md`](../../GLOSSARY.md). Keep each function short and plain, with a docstring that says what is shown and what is returned (see [`CLAUDE.md`](../../CLAUDE.md)).

## Adding an EDA function

Pick the topic module the function belongs to (see the layout below), here called `<topic>`.

1. Write it in the pandas topic module, `src/at_ds_toolkit/eda/pandas_eda/<topic>.py`. A table it displays goes through the package's one display helper, `_show_whole` in `_helpers.py`, most often in display form (`_show_whole(_display_form(table))`), so that it is shown whole.
2. Write its mirror in the polars topic module of the same name, `src/at_ds_toolkit/eda/polars_eda/<topic>.py`, with the same name and arguments.
3. Add it to both packages' `__all__`: import it from the topic module in `pandas_eda/__init__.py` and `polars_eda/__init__.py`, and list it in each `__all__`. A test fails if the two lists differ.
4. Test each on hand-built frames with edge cases (empty, all missing, constant, single row, mixed types), in `tests/pandas_eda/test_<topic>.py` and `tests/polars_eda/test_<topic>.py`. Put the hand-built data, with the expected values worked out by hand beside it, in `tests/data/<topic>.py`. A plain frame is built in the test that uses it, from a dict of the data module (`pd.DataFrame(LEAKAGE)`). A frame that takes more, such as a dtype set by hand, rows cut off or a column added, is one function in the data module, named for the data, that takes `"pandas"` or `"polars"` and returns the frame (`constant_dates("pandas")`). Nothing is added to `tests/conftest.py`: it holds only what does something for many topics, such as recording the figures shown and reading the demo data. Tests call the function through the package (`pandas_eda.fn(...)`), never through a topic module. Plot functions get a smoke test only.
5. Add a parity test in `tests/parity/test_<topic>.py` that feeds the same data to both packages and compares the results. It parametrizes over the data itself, the dict or the named function, with `pytest.param(LEAKAGE, id="leakage")`, and builds both frames with `frame(data, "pandas")` and `frame(data, "polars")` from `tests/data/__init__.py`. If it returns a table, also add a call to `TABLE_CALLS_ON_THE_DEMO_DATA` in `tests/data/overview.py`, which checks that `downcast` changes none of its tables; a test fails if it is missing.
6. Add a cell that calls it to all four EDA notebooks in `notebooks/eda/`, in the section for its topic module, and a line for it in a note above it: in the blank notebooks, what its output shows and what to look for, written as the [blank notebooks' notes](#layout) are. A test fails if a public function is missing from any of them. Use the notebook script, `scripts/nb.py`: `show --section "<Section>"` prints the section's cells with their ids, `add-cell` inserts the new cell after a named cell id (give it the same id in all four notebooks), and `run` runs the demo notebooks, saves nothing, and prints any cell that raised. See [the guardrails page](../guardrails.md#when-notebooks-are-run) for the commands and for when notebooks are run.
7. Add its docs: its entry in the [function catalogue](functions/index.md), on the topic page of its topic module, `docs/eda/functions/<topic>.md`; its entry in the [reading guide](guide/index.md), on the guide page of the same name, `docs/eda/guide/<topic>.md`; and a line for it, under its topic module, in each of the two indexes, `docs/eda/functions/index.md` and `docs/eda/guide/index.md`. A test fails if any of the four is missing.

A helper used by one topic module stays in that module. A helper used by several goes in the package's private `_helpers` module.

## Demo data

The demo notebooks run on `data/customer_churn.csv`: 5,000 synthetic customers with `churned` (0/1) as the target. It is messy on purpose: fake PII (`full_name`, `email`, `phone`, `dob`, and `contact`, a column of emails), a skewed `income` with a `-999` sentinel, `tenure_months`, a `job_title` with many long levels, `plan` with `""` sentinels, a boolean `autopay`, constant and near-constant columns, a `signup_date` date column, a key `customer_id` with a few duplicate keys, a `referral_source` whose levels are written several ways (case, spaces at the end, a dash or underscore for a space) with some missing values, a `support_note` text column (about 30% missing, a `none` sentinel, complaints about price, outages and cancelling more common among churned customers) and duplicate rows. Every person in it is made up, and `support_note` holds no names, emails or phone numbers.

`customer_id`, `referral_source` and `support_note` come next and are drawn from a second seeded generator, so adding them changed none of the values of the columns before them.

Six columns come last, added for EDA v5 so that its functions have something to find. They are drawn from a third seeded generator, so they too changed no earlier value:

| Column | What it holds | What it is for |
| --- | --- | --- |
| `exit_survey_score` | A whole number from 1 to 5 for churned customers, missing for everyone else. | A feature that leaks the target: the leakage finding, a too-good `iv`, and a column that is mostly missing and has few distinct values. The demo notebooks leave it in so the leakage finding shows. |
| `device_os`, `app_version` | `iOS` or `Android`, and an app version such as `5.1.0`, both missing in the same rows, about a fifth of them. | Two columns missing together, for `top_missing_together` and the missing together finding. |
| `tenure_years` | `tenure_months` divided by 12, rounded to one decimal. | A near copy of `tenure_months`, for the strong correlation finding and the ordered correlation heatmap. |
| `channel`, `offer` | `web` or `store`, and `discount` or `bundle`. The target rate is low (about 7%) where a discount meets the web or a bundle meets the store, and high (about 42%) in the other two cells. | Two features that say little alone (each scores a `cramers_v` under 0.05 in `rank_features`) and a lot together, for the by-segment target rate tables and the pair scan of the quick models spec. |

One column comes last of all, added for EDA v6 and drawn from a fourth seeded generator, so it changed no earlier value either:

| Column | What it holds | What it is for |
| --- | --- | --- |
| `last_updated` | A date and time: missing for about 60% of customers, equal to `signup_date` for about 10%, and later than it for the rest, never earlier. | A second date column, so the demo notebooks show more than one date column and compare two of them. |

The CSV is committed. To rebuild it, run `uv run python data/make_customer_churn.py`; it is seeded, so it writes the same CSV every time. pandas reads `""` as missing, so the pandas demo reads the CSV with `converters={"plan": str}` to keep `plan`'s sentinels.

## Layout

```
src/at_ds_toolkit/eda/pandas_eda/       EDA package for pandas
    __init__.py                         imports the public functions, lists them in __all__
    _helpers.py                         private helpers shared by several topic modules
    pii.py                              topic modules, in this order:
    overview.py                           pii, overview, findings, missing,
    findings.py                           summaries, correlations, distributions,
    missing.py                            dates, target, text
    summaries.py
    correlations.py
    distributions.py
    dates.py
    target.py
    text.py
src/at_ds_toolkit/eda/polars_eda/       the same package for polars, with the same files

tests/pandas_eda/test_<topic>.py        tests for the pandas package, one file per topic module
tests/polars_eda/test_<topic>.py        tests for the polars package, one file per topic module
tests/parity/test_<topic>.py            parity tests, one file per topic module (none for distributions: plots only)
tests/parity/test_public_functions.py   both packages' __all__ match, and list every public function
tests/test_notebooks.py                 every public EDA and modelling function is called in all four
                                          notebooks; the settings cell's settings and their defaults; the
                                          settings filled by one call of settings_from_guess; one cell
                                          making text_df and data_df, downcast only when the setting says;
                                          the overview's date_summary cell, after that one, skipped when
                                          there are no date columns; model_df made by one call that passes the PII setting; each call
                                          runs on its frame, text_df for the text functions and data_df for
                                          the rest; the text section's level_counts cell; the display
                                          limits of the first code cell; the argument each call writes
                                          out; the polars notebooks pass max_rows to every function
                                          that samples; the demos' extra calls; the blank notebooks'
                                          notes keep the section headings, point to the docstrings in
                                          the first note, name no docs page, path or link, say nothing
                                          of skipped cells, and match between pandas and polars; no
                                          notebook holds an output or an execution count;
                                          and the HTML folder is git-ignored
tests/test_docs.py                      every public function has one entry on its topic page and one
                                          line in the index, in both the catalogue and the guide; each
                                          catalogue signature has the code's argument names, order and
                                          defaults, the polars-only max_rows apart, in
                                          test_catalogue_signature_matches_the_code; each guide entry has
                                          its four parts and something to read more; the docs' links lead
                                          to files; the guardrails page, the CI workflow and the pre-commit
                                          hook name the same commands; no page names a gone notebook
                                          script command; and no page or module of the package names a
                                          frame or a setting gone from the notebooks
tests/test_demo_data.py                 the demo CSV is rebuilt exactly by its script, and holds its mess
tests/test_nb_script.py                 the notebook script, run as a command on a tiny hand-built notebook:
                                          what show prints, with a section or without, outputs and errors
                                          included; what add-cell and clear leave in the file; what
                                          clear --check reports; and that run refuses an option it lacks
tests/data/<topic>.py                   hand-built test data with hand-worked expectations, and a
                                          named function for each frame that takes more than the data
tests/conftest.py                       fixtures for many topics: closes and records figures, prints
                                          tables whole, and reads the demo CSV as the demo notebooks do

data/customer_churn.csv                 synthetic, messy customer-churn data, read by the demo notebooks
data/make_customer_churn.py             the seeded script that writes it (not part of the package)

notebooks/eda/pandas_demo.ipynb         every pandas function run on the customer-churn data, then the quick models
notebooks/eda/polars_demo.ipynb         every polars function run on the customer-churn data, then the quick models
notebooks/eda/pandas_blank.ipynb        load your own data, name its PII columns, target and segment, Run all
notebooks/eda/polars_blank.ipynb        the same for polars
notebooks/eda/html/                     git-ignored: each demo notebook as an HTML page with its outputs, and
                                          as the executed notebook, written by scripts/nb.py run --html

scripts/nb.py                           the notebook script: shows a notebook as text, adds a cell to
                                          notebooks, clears them, runs them without saving, and writes
                                          the demos as HTML (see docs/guardrails.md)

docs/eda/index.md                       this page
docs/eda/functions/index.md             the function catalogue: the shared rules, then one line per function
docs/eda/functions/<topic>.md           one page per topic module: each function's signature and what it
                                          shows and returns
docs/eda/guide/index.md                 the reading guide: what it is for, the four parts of an entry,
                                          then one line per function
docs/eda/guide/<topic>.md               one page per topic module: how to read each function's result
```

The notebooks are committed without outputs. To see a demo with its outputs, run `uv run python scripts/nb.py run --html` and open `notebooks/eda/html/pandas_demo.html` or `polars_demo.html` (see [the guardrails page](../guardrails.md#when-notebooks-are-run)).

Each notebook has one section per topic module, in the order above, then a last section, "Quick models", from the modelling package (see below). The settings cell holds `text_columns`, `key_columns` and `date_columns`, each None in all four notebooks, so the guess is used, `date_pairs`, pairs of a first and a second date column for `days_between`, never guessed (an empty list in the blank notebooks, the pair of `signup_date` and `last_updated` in the demos), `downcast = True` and `drop_pii_from_models = False`; the polars notebooks' settings cell also sets `max_rows = 100_000` and passes it to each function that samples (a single call can still be given its own `max_rows`). After the PII screen, the overview section runs `guess_column_kinds` on the screened data, `data_df`; then one cell, a call of `settings_from_guess`, fills each of the three settings still None from the guess, returns `text_columns`, `keys` and `date_columns`, and prints what is used and whether it was guessed or named. A list, even an empty one, is used exactly as given. Each guessed key is checked by `duplicate_keys` on its own, and a named key as named; with no key the cell prints one line and skips. Every guessed date column, in column order, is used for the dates section, whose two date plots are drawn once per date column, in a loop that draws nothing when there are none, and then `calendar_counts` counts the date columns once, in a cell skipped when there are none; `date_columns = []` means no date columns. The dates section ends with `days_between` once per pair of `date_pairs`, in a loop that does nothing when the list is empty. In the demos the guess gives `support_note`, `customer_id`, and `signup_date` and `last_updated`. Right after `settings_from_guess`, one cell makes `text_df`, the text columns of `data_df`, makes `data_df` the data without its text columns, and passes `data_df` through `downcast` when the `downcast` setting is True (the text columns are taken out first, so they stay strings for the text section), so each column is held once. The overview section then runs `overview`, `duplicate_keys` and `date_summary`, one row per date column, in a cell skipped when there are no date columns. Every text function runs on `text_df`, and the text section starts with a `level_counts` cell on `text_df`, to see text repeated many times, with a comment saying to comment it out if the text may hold PII; every other function runs on `data_df`, so a text column is not summarised or plotted as a categorical column. The first code cell sets pandas' display limits to 300 rows and 600 columns, for the frames the owner displays, and the polars notebooks set polars' own table limits to the same; the first note names the VS Code setting `notebook.output.scrolling`, which makes a long output scroll. Each call writes out the one argument most worth changing, with its default value, such as `top_n=10` for `level_counts` and `period="month"` for the date plots.

The blank notebooks' notes are short, for the owner to read before each output. Each names the functions of the cells under it, says what their output shows and what to look for, and explains a technical term, such as Cramér's V, weight of evidence, information value, AUC or TF-IDF, where it is first used. The rules, thresholds and lists of columns are left to the docstrings and these docs, and no note says which cells skip themselves: the `if target is not None:` line of a cell says it. The first note says, in one line with no path or link, that every function has a docstring (`help(eda.findings)`) and an entry in the toolkit's documentation. The text section's note keeps the warning that the text functions show words from the raw text, PII included. The two blank notebooks' notes are the same, but for what differs between pandas and polars, such as `max_rows`. The `##` section headings stay as they are, as the notebook script finds a section by its heading. The demo notebooks' notes say what the demo's outputs show.

The four notebooks end with a "Quick models" section, after the text section, from the `modelling` package (see the [modelling index](../modelling/index.md)): small models fitted to describe the data against the target, then thrown away. It runs on `model_df`, which one call of `quick_models_data` makes from `data_df`: the dataset without its text, key and date columns, and without its PII columns when the `drop_pii_from_models` setting is True. The setting is False by default, so the masked PII columns are features of the quick models unless the owner leaves them out. The section skips itself with one printed line when no target is set. The modelling package is pandas only, as ADR 0001 provides for every area but EDA: a quick model needs only a sample of rows, which pandas holds easily, and its models are fitted by scikit-learn on pandas DataFrames, so a polars mirror would add a second copy to check and nothing to read. The polars `quick_models_data` therefore takes a seeded sample of at most `max_rows` rows, prints "(sample of N of M rows)" when it samples, and returns a pandas DataFrame for this section.
