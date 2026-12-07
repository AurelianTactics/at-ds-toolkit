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

## `guess_column_kinds`

```python
guess_column_kinds(df, min_words=8, min_distinct_pct=95)
```

Shows (in display form, starting with a `column` column) and returns one guessed kind per column, indexed by column name, in column order: `kind` and `reason`. The notebooks use the guess for the text columns, the key and the date column unless the owner names them ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)).

Each column gets exactly one kind; the first rule that matches wins:

| Kind | Rule | `reason` |
| --- | --- | --- |
| `date` | a date dtype | `date dtype` |
| `text` | a string column whose non-missing values average `min_words` words or more (words are the pieces between spaces) | `values average 10.8 words` |
| `key` | an integer or string column whose distinct values number at least `min_distinct_pct` percent of all rows; never on a dataset with no rows | `distinct values number 99.7% of rows` |
| `numeric` | an integer or float column | `integer or float dtype` |
| `categorical` | anything else | `no other kind fits` |

The numbers in `reason` are rounded to 1 decimal. A string column is one whose non-missing values are all strings, so a category column is categorical. An integer column with missing values is stored by pandas as floats, so it is never a key. Changes nothing in `df`.

The polars version returns the same table, as a pandas DataFrame; as in pandas, an integer column with missing values counts as floats and NaN counts as missing.

How to read it: [`guess_column_kinds` in the reading guide](../guide/overview.md#guess_column_kinds).
