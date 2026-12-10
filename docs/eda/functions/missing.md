# `missing`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `missing_summary`

```python
missing_summary(df, na_values=None)
```

Shows (whole, in display form, starting with a `column` column) and returns one row per column with missing values (`n_missing`, `pct_missing`), worst first, indexed by column name.

`na_values` lists sentinels such as `[-999, ""]` to count as missing.

How to read it: [`missing_summary` in the reading guide](../guide/missing.md#missing_summary).

## `top_missing_together`

```python
top_missing_together(df, n=10, na_values=None)
```

Shows (whole, in display form: rounded, with no index column added) and returns the `n` pairs of columns most often missing in the same rows (`column_a`, `column_b`, `correlation`, `n_both_missing`), strongest first by absolute value, each pair once, `column_a` first in `df`. The index is a plain 0..n.

`correlation` is the Pearson correlation of the two columns' missing-or-not values over all rows; `n_both_missing` counts the rows where both are missing. Columns with no missing values, or with every value missing, are left out. `na_values` counts sentinels as missing, as in `missing_summary`.

How to read it: [`top_missing_together` in the reading guide](../guide/missing.md#top_missing_together).
