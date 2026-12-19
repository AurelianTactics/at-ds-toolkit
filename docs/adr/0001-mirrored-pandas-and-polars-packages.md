# Mirrored pandas and polars packages, no shared abstraction

Each EDA function is written twice: once in plain pandas (the `pandas_eda` package) and once in plain polars (the `polars_eda` package), with the same name and arguments. We chose this duplication over a single code path through a dataframe-agnostic layer because the goal of this toolkit is that every function can be read, checked and trusted by eye in the library it targets if needed. Parity tests, not shared code, keep the two packages in agreement.

The two packages mirror each other: they have the same topic modules (`pii`, `overview`, `findings`, `missing`, `summaries`, `correlations`, `distributions`, `dates`, `target`, `text`), and a function and its mirror live in the topic module of the same name. Each package lists its public functions in `__all__`, and a test fails if the two lists differ.

The mirror rule covers EDA only. Future areas of the toolkit (each a package beside `eda`, such as modelling) default to pandas only. The `modelling` package reuses the pandas EDA package's private helpers (`pandas_eda/_helpers.py`: the target rules, the level rules, the column kinds and the display form), so it depends on them: a change to those helpers changes the quick models too. The training pipeline's pull stage (`pipeline/pull.py`) is a second such use: it calls the pandas EDA package's private `_pii_reasons` (`pandas_eda/pii.py`) to find a column that looks like PII. It calls the helper, not the public function, `screen_pii`, which displays and masks, and the pipeline masks nothing (ADR 0009). So a change to `_pii_reasons` changes which columns stop a pull too.

## Consequences

- Every new EDA function is added to both packages, in the topic module of the same name, and to both packages' `__all__`, with a parity test.
- The polars functions return their summaries as pandas DataFrames, and follow pandas behaviour where the two libraries differ (for example, NaN counts as missing).
- The polars `screen_pii` and `downcast` return a polars DataFrame, not pandas: they return the dataset itself, screened or downcast, which is then passed to every other polars function.
- Some polars functions take one extra argument, `max_rows`, because they sample large data: the plot functions `plot_numeric_distributions` and `plot_numeric_by_target` before plotting, the text functions `top_ngrams`, `top_tfidf` and `nmf_topics` before passing a text column to scikit-learn, which holds every value as a Python string, and `quick_models_data` before handing the quick models a pandas DataFrame.
