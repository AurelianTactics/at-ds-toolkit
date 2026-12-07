# `overview`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `overview`

```python
overview(df)
```

Prints the dataset's size, each column's dtype and non-missing count, memory use, and the number of duplicate rows. Returns nothing.

How to read it: [`overview` in the reading guide](../guide/overview.md#overview).

## `duplicate_keys`

```python
duplicate_keys(df, columns, top_n=10)
```

Shows (in display form: with no index column added) and returns the duplicate keys of the key made of `columns` (one column or several taken together): one row per key value that more than one row has, with a plain 0..n index: the key columns, then `n_rows`.

Most rows first; ties go to the key that sorts first as text, column by column; at most `top_n` rows. Rows with a missing value in any key column are left out.

First prints `Rows that share their key with another row: N (K duplicate keys)`, counting every duplicate key, then, only when rows were left out, `Rows left out for a missing key value: M`.

With no duplicate keys the table is empty but has its columns. An unknown column raises `ValueError`.

The polars version prints the same lines; as in pandas, NaN counts as missing and an integer key column with missing values is shown as floats.

How to read it: [`duplicate_keys` in the reading guide](../guide/overview.md#duplicate_keys).
