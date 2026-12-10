# `overview`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `overview`

```python
overview(df)
```

Prints the dataset's size, each column's dtype and non-missing count, memory use, and the number of duplicate rows. Returns nothing.

Every column is listed with its dtype and non-missing count, whatever the number of columns and rows. The pandas version prints pandas' own `info()` output, made to list every column and every count: left to pandas' limits (`display.max_info_columns` and `display.max_info_rows`), it would drop the per-column lines above 100 columns and the counts above 1,690,785 rows.

How to read it: [`overview` in the reading guide](../guide/overview.md#overview).

## `duplicate_keys`

```python
duplicate_keys(df, columns, top_n=10)
```

Shows (whole, in display form: with no index column added) and returns the duplicate keys of the key made of `columns` (one column or several taken together): one row per key value that more than one row has, with a plain 0..n index: the key columns, then `n_rows`.

Most rows first; ties go to the key that sorts first as text, column by column; at most `top_n` rows. Rows with a missing value in any key column are left out.

First prints `Rows that share their key with another row: N (K duplicate keys)`, counting every duplicate key, then, only when rows were left out, `Rows left out for a missing key value: M`.

With no duplicate keys the table is empty but has its columns. A column named twice is used once. An unknown column raises `ValueError`.

The polars version prints the same lines; as in pandas, NaN counts as missing and an integer key column with missing values is shown as floats.

How to read it: [`duplicate_keys` in the reading guide](../guide/overview.md#duplicate_keys).

## `guess_column_kinds`

```python
guess_column_kinds(df, min_words=8, min_distinct_pct=95)
```

Shows (whole, in display form, starting with a `column` column) and returns one guessed kind per column, indexed by column name, in column order: `kind` and `reason`. The notebooks use the guess for the text columns, the key and the date column unless the owner names them ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)).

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

## `settings_from_guess`

```python
text_columns, keys, date_column = settings_from_guess(kinds, text_columns=None, key_columns=None, date_column=None)
```

Returns the text columns, the keys and the date column to use, in that order: each setting left as None filled from `kinds`, the table of `guess_column_kinds`, and each named setting used as given ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)). No dict and no settings object: three values.

| Setting | None gives | Named gives |
| --- | --- | --- |
| `text_columns` | the columns whose kind is `text`, as a list | the list as given, even an empty one |
| `key_columns` | each column whose kind is `key` as a key on its own: `[["customer_id"]]`, or `[["a"], ["b"]]` for two | one key of the named columns: `[["customer_id", "day"]]`; an empty list gives no keys, `[]` |
| `date_column` | the first column, in column order, whose kind is `date`, or None when there is none | the name as given |

Prints one line per setting, saying what is used and whether it was guessed or named:

```
Text columns: ['support_note'] (guessed)
Key columns: ['customer_id'] (guessed, each a key on its own)
Date column: signup_date (guessed)
```

A named setting prints `(named)`, and named key columns `(named, one key)`. When more than one date column is guessed, a fourth line prints the others: `Other date columns: [...]`.

It applies the guess and makes none of its own: only `guess_column_kinds` guesses. It checks no column against the data, raises nothing of its own, and shows no table. The notebooks call it once, after `guess_column_kinds`, and check each key with `duplicate_keys`.

The polars version is the same: `kinds` is a pandas DataFrame in both packages.

How to read it: [`settings_from_guess` in the reading guide](../guide/overview.md#settings_from_guess).

## `downcast`

```python
downcast(df, max_distinct_pct=50)
```

Returns `df` downcast: stored in smaller dtypes that hold exactly the same values. The returned frame shares the columns it did not downcast with `df`, and holds new columns only for those downcast, so the memory the cell adds is only the smaller columns. Two rules, and nothing else changes:

| Column | Becomes | When |
| --- | --- | --- |
| a 64-bit integer column | 32-bit | every non-missing value fits (from -2,147,483,648 to 2,147,483,647) |
| a string column | a category | its distinct values number at most `max_distinct_pct` percent of its non-missing rows |

Floats, booleans, dates, smaller integers and every other column are left alone. A string column is one whose non-missing values are all strings; a column with no non-missing value is not one. An integer column with missing values is stored by pandas as floats, so it is left alone, unless it is pandas' nullable `Int64`, which becomes `Int32` and keeps its missing values. Changes nothing in `df`.

Prints one line and shows no table, e.g. `Downcast 15 of 24 columns: 4 integer to 32-bit, 11 string to category. Memory: 4.4 MB before, 1.7 MB after.` The memory counts every string, as `overview` does.

The notebooks downcast `data_df` in the cell that takes its text columns out into `text_df`, when the `downcast` setting is True (the default): the text columns are taken out first, so they stay strings for the text section. Every other function gives the same table on the downcast data as on the original.

The polars version follows the same rules (Int64 to Int32, String to Categorical) and returns a polars DataFrame, to be passed to the other polars functions. An integer column with missing values holds nulls in polars, so it is downcast when its values fit. The memory is polars' estimate, as in `overview`, so the two packages print different sizes.

How to read it: [`downcast` in the reading guide](../guide/overview.md#downcast).

## `quick_models_data`

```python
model_df = quick_models_data(df, kinds, keys, date_column, pii_columns, drop_pii=False)
```

Returns the data the quick models run on, a new pandas DataFrame: `df` without the columns that are not features. `kinds` is the table of `guess_column_kinds`, and `keys` and `date_column` are as `settings_from_guess` returns them. Left out:

| Columns | Left out |
| --- | --- |
| every column of every key in `keys` | always |
| every column whose kind is `date`, and `date_column` when it is not one of them | always |
| `pii_columns` | only when `drop_pii` is True |

A column to leave out that `df` does not hold is passed over, with no error. The other columns keep their order. Changes nothing in `df`, and displays and prints nothing.

By default the masked PII columns are kept, as the rest of the notebook shows them. A masked column has as many levels as the values it hides, often hundreds or thousands: each distinct value gets its own stand-in. The quick models reduce it to its most frequent levels, `(other)` and `(missing)`, so it says little but which rows are missing, while it costs time and can put a noise pair in the table of `top_feature_pairs`. The notebooks pass the `drop_pii_from_models` setting as `drop_pii`: False (the default) keeps the PII columns, True leaves them out of the quick models. They stay masked, and shown, everywhere else.

The notebooks call it once, at the top of the Quick models section, on `data_df`, which has no text columns already.

The polars version takes one more argument, `max_rows=100_000`, and returns a pandas DataFrame, for the modelling package, which is pandas only. When `df` has more than `max_rows` rows it returns a seeded random sample of `max_rows` rows, the same sample on every run, and prints `(sample of N of M rows)`; with no more it keeps every row, in order, and prints nothing. Its string and category columns become pandas `object` columns of strings; an integer column with missing values becomes `float64`, and a boolean one `object`, with NaN or None for the missing values.

How to read it: [`quick_models_data` in the reading guide](../guide/overview.md#quick_models_data).
