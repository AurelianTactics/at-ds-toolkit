# `overview`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `overview`

**What it is**

The first look at a dataset as a whole: its rows and columns, each column's dtype and non-missing count, its memory use and its duplicate rows. It answers "what have I got, and is it what I expected?"

**What to look for**

- A row count far from the one you expected: a file cut short, or a join that repeated rows.
- Numbers held as strings (`object` in pandas): often a stray value such as `"unknown"`, which `level_counts` will show.
- A non-missing count below the row count: run `missing_summary`.
- Duplicate rows, such as the 10 in the demo data. Decide whether they are real repeats or a loading mistake, then check the key with `duplicate_keys`.

**Traps**

- A sentinel counts as present: the 195 `-999`s in `income` are non-missing here. `missing_summary` counts them once they are named in `na_values`.
- Two rows for the same customer that differ in one column are not duplicate rows; `duplicate_keys` finds them.
- A dtype says how a column is stored, not what it means: the 0/1 `churned` is a numeric column, so it is summarised as numbers, though it holds two classes.

**Read more**

- [Wikipedia: Data profiling](https://en.wikipedia.org/wiki/Data_profiling), on the first checks of a dataset.
- [pandas: `DataFrame.info`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.info.html)
- [pandas: `DataFrame.duplicated`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html)

What it shows and returns: [`overview` in the function catalogue](../functions/overview.md#overview).

## `duplicate_keys`

**What it is**

Checks a key: the column, or columns taken together, meant to identify each row [a primary key]. It lists the duplicate keys, the key values that more than one row has, and how many rows have each. It answers "does each row stand for one thing?"

**What to look for**

- The printed count of rows that share their key. Zero means the key holds.
- That count set against `overview`'s duplicate rows. In the demo data `customer_id` has 16 duplicate keys and the data has 10 duplicate rows: 10 keys come from repeated rows, which can be dropped, and 6 are shared by rows that differ, which need a look.
- A key value with far more rows than the rest: often a default such as `0` or `UNKNOWN`, not a real customer.

**Traps**

- The table stops at `top_n` keys; the printed counts cover them all.
- Rows with a missing key value are left out, so a key that is often missing can look clean. Read the line that counts them.
- A key written two ways, such as `C00252` and `c00252`, is two key values, so that repeat is not found.

**Read more**

No further reading.

What it shows and returns: [`duplicate_keys` in the function catalogue](../functions/overview.md#duplicate_keys).

## `guess_column_kinds`

**What it is**

A guess of each column's kind: numeric, categorical, date, text or key, with the reason for it. It is the one place where kinds are guessed ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)): the notebooks use it for the text columns, the key and the date column unless you name them, and every other function still treats a column by its dtype. It answers "what does each column look like it is, and why?"

**What to look for**

- Every `text`, `key` and `date` row, since the notebook acts on them: text columns get the text section and are left out of the others, each key is checked by `duplicate_keys`, and the first date column gets the dates section. In the demo data that is `support_note` (its notes average 10.8 words), `customer_id` (99.7% of rows hold a distinct value; the rest are its duplicate keys) and `signup_date`.
- A column you know to be a key that is not guessed as one: fewer than 95% of its rows hold a distinct value, so it has many duplicate keys or missing values. Name it in `key_columns` and read `duplicate_keys`.
- A numeric column that is really a set of codes, such as a 0/1 flag or a region number: it is guessed numeric by its dtype. The guess cannot change the data; turn it into strings yourself if you want it treated as categorical.
- A `reason` close to its threshold: a nudge to the data would change the kind.

**Traps**

- The thresholds are rules of thumb. Raising `min_words` makes fewer columns text; lowering it lets short labels in. Lowering `min_distinct_pct` finds keys with more duplicate keys, but also near-unique columns that are not keys, such as a masked email (94.1% distinct in the demo data, just under 95%).
- A categorical column with long levels, such as `job_title`, can look like text: its titles average 6.3 words, so it stays categorical at 8, but lower `min_words` to 6 and it becomes a text column and leaves every other section. Look at `level_counts`: text has few repeated values, a categorical column has a short list of levels that repeat.
- Dates stored as text are not a date column: only a date dtype is. Parse them when you load the data.
- A key made of several columns is never guessed, and a guessed key is always one column: name a key of several columns in `key_columns`.
- PII columns are guessed on their stand-ins after the screen, so a masked name or email is guessed as what its stand-ins look like. Only you decide which columns are PII.
- An integer key with a missing value is read by pandas as floats, so it is guessed numeric, not a key.

**Read more**

- [Wikipedia: Statistical data type](https://en.wikipedia.org/wiki/Statistical_data_type), on the kinds a column of data can be.
- [pandas: `api.types.infer_dtype`](https://pandas.pydata.org/docs/reference/api/pandas.api.types.infer_dtype.html), which tells a column of strings from a column of mixed values.

What it shows and returns: [`guess_column_kinds` in the function catalogue](../functions/overview.md#guess_column_kinds).
