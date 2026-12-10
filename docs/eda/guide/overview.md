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

A guess of each column's kind: numeric, categorical, date, text or key, with the reason for it. It is the one place where kinds are guessed ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)): the notebooks use it for the text columns, the key and the date columns unless you name them, and every other function still treats a column by its dtype. It answers "what does each column look like it is, and why?"

**What to look for**

- Every `text`, `key` and `date` row, since the notebook acts on them: text columns get the text section and are left out of the others, each key is checked by `duplicate_keys`, and each date column gets the date plots of the dates section. In the demo data that is `support_note` (its notes average 10.8 words), `customer_id` (99.7% of rows hold a distinct value; the rest are its duplicate keys), and `signup_date` and `last_updated`.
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

## `settings_from_guess`

**What it is**

The step from the guess to the settings the notebook runs on: the text columns, the keys and the date columns. Each setting you left as None is filled from the kinds of `guess_column_kinds`; each one you named is used as you named it. It makes no guess of its own ([ADR 0003](../../adr/0003-column-kinds-are-guessed-in-one-place.md)). It answers "what will the rest of the notebook use, and did I choose it or was it guessed?"

**What to look for**

- `(guessed)` or `(named)` on each line: a guessed setting is worth a look in the table of `guess_column_kinds` above it. In the demo data all three are guessed: `support_note`, `customer_id`, and `signup_date` and `last_updated`.
- The `Date columns` line: the dates section draws its date plots once for each. To leave one out, name the others in `date_columns`; `date_columns = []` turns the date plots off.
- A guessed key list with several columns: each is checked by `duplicate_keys` on its own. If they make one key together, name them in `key_columns`.
- `Text columns: []` when you know there is free-form writing: its values are too short for the guess. Name the column in `text_columns`, or it is treated as categorical.

**Traps**

- A named setting is not checked: a misspelt column passes here and fails later, in the first function that uses it.
- An empty list and None differ. `[]` means none: no text columns, or no key, so `duplicate_keys` is skipped. None means "use the guess".
- Key columns you name are one key of all of them, never a key each. To check two keys apart, leave `key_columns` as None and let both be guessed, or call `duplicate_keys` once per key yourself.
- The settings are read once, when the cell runs. After changing the settings cell, run the notebook again from the top.

**Read more**

No further reading.

What it shows and returns: [`settings_from_guess` in the function catalogue](../functions/overview.md#settings_from_guess).

## `downcast`

**What it is**

The dataset, downcast: each column stored in a smaller dtype that holds exactly the same values, where one exists. A 64-bit integer column whose values all fit in 32 bits takes half the memory, and a string column whose values repeat is stored as a category: each distinct string once, and a small number per row that points at it. It answers "how much memory does this data need, without changing a value?"

**What to look for**

- The memory before and after. The demo data drops from 4.4 MB to 1.7 MB in pandas: most of it is strings, and 11 of its string columns repeat enough to become categories. On data that is mostly floats, little changes.
- A string column you expected to become a category that did not: more than half of its non-missing values are distinct, so it is close to a key or holds free text. `categorical_summary` shows its distinct values.
- A 64-bit integer column that stays 64-bit: a value lies beyond about ±2.1 billion. Often a key, a timestamp in nanoseconds, or a sentinel such as `99999999999`.
- Nothing else: every other function gives the same table on the downcast data, which a test checks on the demo data. If a summary ever differs, that is a bug.

**Traps**

- Floats are left alone on purpose. A 32-bit float holds only about 7 significant digits, so most 64-bit floats change when stored in it: `0.1` becomes `0.100000001`, and an income of `123456789.5` loses its last digits. Means, sums and correlations would shift in their last places, and telling which columns would survive means checking every value. Floats are left as they are, so no value is ever rounded.
- Arithmetic on a 32-bit column stays 32-bit in your own code: multiplying two large values can overflow without an error. Cast it back with `astype("int64")` (polars: `cast(pl.Int64)`) before such sums.
- A category accepts only its own levels: in pandas, setting a value to a string it has never held raises an error. Add the level, or turn the column back into plain values with `astype(object)`, first.
- `max_distinct_pct` is a rule of thumb. Raise it and columns closer to a key become categories, each saving less, since a category of nearly unique strings still stores every string once. Lower it and only columns with a few levels are touched.
- The copy is made before the old data is let go, so for a moment both are in memory. On data close to the memory limit, load fewer columns instead.
- pandas holds an integer column with missing values as floats, so it is left alone (a nullable `Int64` column is downcast to `Int32`); polars holds it as integers with nulls, so it is downcast. The memory sizes also differ: pandas counts every string, polars gives its estimate. The two packages print different lines on the same data.

**Read more**

- [Wikipedia: Single-precision floating-point format](https://en.wikipedia.org/wiki/Single-precision_floating-point_format), on why a 32-bit float holds about 7 digits.
- [pandas: Scaling to large datasets](https://pandas.pydata.org/docs/user_guide/scale.html), on using efficient dtypes.
- [pandas: Categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html)

What it shows and returns: [`downcast` in the function catalogue](../functions/overview.md#downcast).

## `quick_models_data`

**What it is**

The data the quick models are fitted on, `model_df`: the dataset without its keys and its date columns, which are not features, and without its PII columns when the `drop_pii_from_models` setting is True. In polars, it is also where the quick models' sample is taken and turned into pandas. It answers "which columns will the quick models see?"

**What to look for**

- The masked PII columns among the features of the quick models' tables, while `drop_pii_from_models` is False. A masked column has as many levels as the values it hides, often hundreds or thousands, so the quick models reduce it to its most frequent levels, `(other)` and `(missing)`. In the demo data all five sit at or below `(random noise)` in `quick_importance`, and `phone` with `autopay` reaches the table of `top_feature_pairs` with a gain of 0.013, which is noise. Set `drop_pii_from_models = True` to leave them out; they stay masked, and shown, everywhere else.
- In polars, the `(sample of N of M rows)` line: the quick models are fitted on that many rows, not all of them.
- A column you know is not a feature, such as a second column that identifies each row but was not guessed as a key: it is still in `model_df`. Name it in `key_columns`, or leave it out of the call of a quick model with its `columns` argument.

**Traps**

- PII apart, only the keys and the date columns of the settings and every column whose guessed kind is date are left out. A key you named replaces the guessed ones, so a guessed key you did not name stays in as a feature; a guessed date column is left out whatever you named.
- The PII columns are left out only by the setting. A column that looks like PII but is not in `pii_columns` is neither masked nor left out: add it to the screen.
- `drop_pii_from_models` changes the quick models only. The masked columns are still summarised, plotted and checked in every other section.
- In polars, a larger `max_rows` fits the quick models on more rows and takes longer; the sample is the same on every run, so two runs give the same tables.

**Read more**

No further reading.

What it shows and returns: [`quick_models_data` in the function catalogue](../functions/overview.md#quick_models_data).
