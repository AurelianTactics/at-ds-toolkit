# Mirrored pandas and polars modules, no shared abstraction

Each EDA function is written twice: once in plain pandas (`pandas_eda`) and once in plain polars (`polars_eda`), with the same name and arguments. We chose this duplication over a single code path through a dataframe-agnostic layer (such as narwhals) because the goal of this toolkit is that every function can be read, checked and trusted by eye in the library it targets. Parity tests, not shared code, keep the two modules in agreement.

## Consequences

- Every new function is added to both modules, with a parity test.
- The polars functions return their summaries as pandas DataFrames, and follow pandas behaviour where the two libraries differ (for example, NaN counts as missing).
- Two polars plot functions, `plot_numeric_distributions` and `plot_numeric_by_target`, take one extra argument, `max_rows`, because they sample large data before plotting.
