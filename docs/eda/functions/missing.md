# `missing`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `missing_summary`

```python
missing_summary(df, na_values=None)
```

Shows (in display form, starting with a `column` column) and returns one row per column with missing values (`n_missing`, `pct_missing`), worst first, indexed by column name.

`na_values` lists sentinels such as `[-999, ""]` to count as missing.

How to read it: [`missing_summary` in the reading guide](../guide/missing.md#missing_summary).
