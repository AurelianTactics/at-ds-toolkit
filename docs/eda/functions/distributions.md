# `distributions`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `plot_numeric_distributions`

```python
plot_numeric_distributions(df, columns=None)
```

Draws one 8×4-inch histogram figure per numeric column (or the named `columns`), in column order, ignoring missing values. Each figure is titled with its column's name ("(all missing)" for a column with no values), shown and closed straight away. Returns nothing.

The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample, and each figure's title says "(sample of N of M rows)".

How to read it: [`plot_numeric_distributions` in the reading guide](../guide/distributions.md#plot_numeric_distributions).

## `plot_categorical_distributions`

```python
plot_categorical_distributions(df, columns=None, top_n=10)
```

Draws one bar plot figure per categorical column (or the named `columns`), in column order, with the counts of its `top_n` most frequent non-missing values. Each figure is titled with its column's name, shown and closed straight away; it is 8 inches wide and max(3, 0.35 × bars) inches tall. Labels over 30 characters are cut to their first 29 plus `…`.

Counted on all rows in both packages. Returns nothing.

How to read it: [`plot_categorical_distributions` in the reading guide](../guide/distributions.md#plot_categorical_distributions).
