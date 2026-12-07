# EDA function catalogue

Every public EDA function, grouped by topic module. Each one is in both packages, in the topic module of the same name: `src/at_ds_toolkit/eda/pandas_eda/<topic>.py` and `src/at_ds_toolkit/eda/polars_eda/<topic>.py`. Call them through the package:

```python
from at_ds_toolkit.eda import pandas_eda as eda   # or: polars_eda as eda
```

The polars versions return their summaries as pandas DataFrames; the one exception is `screen_pii`, which returns the screened dataset as a polars DataFrame. For the rules and the steps for adding a function, see the [EDA index](index.md).

## `pii`

| Function | What it shows and returns |
| --- | --- |
| `screen_pii(df, columns, method="mask")` | Returns a copy of `df` with the PII columns named in `columns` masked or cleared; `df` itself is not changed. Run it first, before anything is shown. `method="mask"` turns each distinct non-missing value into `<column>_<k>`, k counting from 1 in order of first appearance (a repeated value keeps its stand-in), keeps missing values missing, and makes the column text whatever its dtype. `method="clear"` makes every value of the column missing and keeps the column. A column named twice is screened once. An unknown column or any other `method` raises `ValueError`. It also prints the other columns that look like PII, one line each with all of its reasons, in column order, such as `Not screened, may be PII: contact (values look like emails)`, so the owner can add them and run it again; it never changes them, and never suggests a column already named. A column looks like PII when its name, lowercased, contains `name`, `email`, `phone`, `mobile`, `ssn`, `social`, `dob`, `birth`, `address`, `street`, `zip`, `postal`, `passport` or `license`, or has `ip` as a whole word (split on non-letters, so `ship` and `tip` do not count); or, for a text column only, when more than half of its first 1,000 non-missing values fully match an email, a US SSN (`ddd-dd-dddd`) or a phone number (7 to 15 digits with an optional `+`, spaces, dots, dashes or parentheses; a value shaped like an SSN counts as an SSN only). When no other column looks like PII it prints `No other column looks like PII.` `screen_pii(df, [])` changes nothing and only prints the suggestions. Shows no table. The polars version prints the same lines and returns a polars DataFrame, to pass to the other polars functions. |

**Display form.** Snowflake's table widget does not show a DataFrame's index. So a function below that shows its table "in display form" shows it with its index turned into plain columns, first (an index of column names becomes a `column` column, a named index keeps its names, such as `feature` and `level`; a plain 0..n index is left alone), with two-level column headers flattened to `segment | statistic` (such as `female | n`), and with every float rounded to 3 decimals. The table it returns is unchanged: it keeps its index and full precision.

## `overview`

| Function | What it shows and returns |
| --- | --- |
| `overview(df)` | Prints the dataset's size, each column's dtype and non-missing count, memory use, and the number of duplicate rows. Returns nothing. |
| `duplicate_keys(df, columns, top_n=10)` | Shows (in display form: with no index column added) and returns the duplicate keys of the key made of `columns` (one column or several taken together): one row per key value that more than one row has, with a plain 0..n index: the key columns, then `n_rows`. Most rows first; ties go to the key that sorts first as text, column by column; at most `top_n` rows. Rows with a missing value in any key column are left out. First prints `Rows that share their key with another row: N (K duplicate keys)`, counting every duplicate key, then, only when rows were left out, `Rows left out for a missing key value: M`. With no duplicate keys the table is empty but has its columns. An unknown column raises `ValueError`. The polars version prints the same lines; as in pandas, NaN counts as missing and an integer key column with missing values is shown as floats. |

## `missing`

| Function | What it shows and returns |
| --- | --- |
| `missing_summary(df, na_values=None)` | Shows (in display form, starting with a `column` column) and returns one row per column with missing values (`n_missing`, `pct_missing`), worst first, indexed by column name. `na_values` lists sentinels such as `[-999, ""]` to count as missing. |

## `summaries`

| Function | What it shows and returns |
| --- | --- |
| `numeric_summary(df, percentiles=None)` | Shows (in display form, starting with a `column` column, with `count` as a whole number) and returns one row per numeric column (integer or float), indexed by column name: the `describe` statistics with the chosen percentiles (fractions, default `[0.25, 0.5, 0.75]`), plus `n_zeros` and `n_unique`. |
| `categorical_summary(df)` | Shows (in display form, starting with a `column` column) and returns one row per categorical column (string, category, boolean), indexed by column name: `n_unique` distinct non-missing values, the most frequent value `top` (ties go to the value that sorts first as text, whatever the declared order of the categories) and `top_pct`, its percent of all rows. |
| `level_counts(df, columns=None, top_n=10)` | Shows (in display form: rounded, with no index column added) and returns, for every column of every dtype (or the named `columns`), the counts of its levels: its `top_n` most frequent non-missing values (ties go to the value that sorts first as text), then `(other)` for the rest, then `(missing)`, which is never cut off. One long table with a plain 0..n index: `column`, `level` (text; -0.0 reads as 0.0), `n` and `pct` (percent of all rows, so each column's adds up to 100). An unknown column raises `ValueError`. |
| `similar_levels(df, columns=None)` | Shows (with no index column added) and returns the levels of every categorical column (or the named `columns`) that are the same thing written differently: levels whose shared form (the text lowercased, each run of characters that are not letters or digits made one space, spaces at the ends removed) is shared with another level of the same column. `Web Search`, `web-search` and `WEB_SEARCH ` share `web search`; `E-mail` and `email` do not. One long table with a plain 0..n index: `column`, `shared_form`, `level` (text) and `n`. In column order, then groups by their total rows (most first; ties go to the shared form that sorts first as text), then levels by `n` (most first; ties go to the level that sorts first as text). Missing values are not a level. When nothing is found it prints `No column has similar levels.` and returns the empty table. Only reports: `df` is not changed. A named column that is unknown or not categorical raises `ValueError`. |

## `correlations`

| Function | What it shows and returns |
| --- | --- |
| `top_correlations(df, n=10)` | Shows (in display form: rounded, with no index column added) and returns the `n` most strongly correlated pairs of numeric columns (`column_a`, `column_b`, `correlation`), strongest first by absolute value, each pair once. Pearson, from the rows where both values are present; constant columns and undefined pairs are left out. |
| `plot_correlation_heatmap(df)` | Draws the same correlations as a lower-triangle heatmap on a fixed -1 to 1 scale. Returns nothing. |

## `distributions`

| Function | What it shows and returns |
| --- | --- |
| `plot_numeric_distributions(df, columns=None)` | Draws one 8×4-inch histogram figure per numeric column (or the named `columns`), in column order, ignoring missing values. Each figure is titled with its column's name ("(all missing)" for a column with no values), shown and closed straight away. Returns nothing. The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample, and each figure's title says "(sample of N of M rows)". |
| `plot_categorical_distributions(df, columns=None, top_n=10)` | Draws one bar plot figure per categorical column (or the named `columns`), in column order, with the counts of its `top_n` most frequent non-missing values. Each figure is titled with its column's name, shown and closed straight away; it is 8 inches wide and max(3, 0.35 × bars) inches tall. Labels over 30 characters are cut to their first 29 plus `…`. Counted on all rows in both packages. Returns nothing. |

## `dates`

| Function | What it shows and returns |
| --- | --- |
| `plot_counts_over_time(df, column, period="month", segment=None, n_segments=5)` | Draws one 8×4-inch line plot of the number of rows in each period of the date column `column` (a date or datetime dtype; a column of text raises `ValueError` saying to parse it first), titled `<column> by <period>`, shown and closed straight away. `period` is `"day"`, `"week"` (weeks start on Monday), `"month"`, `"quarter"` or `"year"`. Rows with a missing date are left out, and their count is printed when there are any. Returns, without displaying it, a table indexed by `period` (each period's first day), with every period from the first to the last, empty ones counted as 0: one column `n`, or with a `segment`, one column per segment (formed as in `target_rate_by_segment` with `n_segments`, including `(other)` and `(missing)`), drawn as one line each with a legend. With no rows to plot it prints `No rows to plot.`, draws nothing and returns the empty table. An unknown column or period, or a `segment` that is not a categorical or numeric column (such as a date column), raises `ValueError`. The polars version counts all rows and returns a pandas DataFrame. |

## `target`

| Function | What it shows and returns |
| --- | --- |
| `plot_numeric_by_target(df, target, columns=None)` | Draws one 8×4-inch violin plot figure per numeric feature (or the named `columns`), in column order, split by the classes of `target`, whatever its dtype (a 0/1 integer target works), with one violin per class in sorted class order. Each figure is titled with its feature's name ("(all missing)" for a feature with no values), shown and closed straight away. Shows (in display form: rounded, with no index column added) and returns a table of each feature's `mean` and `median` per class. Rows with a missing target are left out. The polars version takes `max_rows=100_000`: larger data is plotted from a seeded random sample, and each figure's title says "(sample of N of M rows)", but the table is always computed on all rows. |
| `target_rate_table(df, target, columns=None, top_n=10, n_buckets=10)` | Shows (in display form, starting with `feature` and `level` columns) and returns, for a binary `target` (0/1 or True/False; 1/True is the positive class), one row per level of each categorical and numeric feature (or the named `columns`; never date columns), indexed by (`feature`, `level`) under an `(all rows)` baseline: `n`, `pct_rows` (percent of rows with a known target), `n_positive` and `target_rate` (`n_positive / n`, 0 to 1). A categorical feature's levels are its `top_n` most frequent values, then `(other)`; a numeric feature's are its values if it has `n_buckets` or fewer, else `pd.qcut` equal-frequency buckets labelled like `(22.0, 28.0]`; then `(missing)`. Levels are text, and -0.0 reads as 0.0. Rows with a missing target are left out; any other target raises `ValueError`. |
| `target_rate_by_segment(df, target, segment, columns=None, top_n=10, n_buckets=10, n_segments=5)` | Shows (in display form, starting with `feature` and `level` columns, then flattened headers such as `(all) \| n` and `female \| target_rate`) and returns the rows of `target_rate_table` (same target, features and levels; the `segment` feature is never a row), with two-level columns, segment then statistic: an `(all)` column group over all rows, then one column group per segment, each holding `n` and `target_rate`. The segments are the levels of `segment` (categorical or numeric), formed by the same rules with `n_segments` in place of `top_n` and `n_buckets`. A level with no rows in a segment shows `n` 0 and a missing `target_rate`. A `segment` that is the target, is not a column, is a date column or is named in `columns` raises `ValueError`. |
| `plot_target_rate_by_segment(df, target, segment, columns=None, top_n=10, n_buckets=10, n_segments=5)` | Draws what `target_rate_by_segment` returns (same arguments, features, levels, segments and errors) as one heatmap figure per feature, in column order: rows are the feature's levels, columns `(all)` then the segments. Each cell is annotated with its `target_rate` and `n`; a cell with `n` 0 is blank. Colours run from 0 to 1, diverging around the `(all rows)` baseline rate. Each figure is 8 inches wide, taller with more levels, titled with the feature's name, shown and closed straight away. Returns nothing. The polars version draws from all rows; it takes no `max_rows`. |
| `rank_features(df, target, columns=None, top_n=10, n_buckets=10)` | Shows (in display form: rounded, with no index column added) and returns every feature of `target_rate_table` (same target, features, levels and errors; rows with a missing target left out) scored against the target, one row each: `feature`, `n_levels`, `cramers_v` and `auc`, strongest `cramers_v` first, ties in column order. `cramers_v` is the plain Cramér's V (no bias correction, 0 to 1) of the feature's levels, `(other)` and `(missing)` included, against the two classes; a feature with a single level, or a target with a single class, scores 0. `auc`, for numeric features only, is the chance that a positive-class row has a higher value than an other-class row, ties counting half, from the rows where the feature is present: above 0.5 when higher values go with the positive class. It is missing for a categorical feature and when either class has no rows with a value. Tells you which target rate tables to read first. |

## `text`

Text columns are named by the caller, in `columns`: a column that is not in the data, or does not hold strings, raises `ValueError`. Missing values are ignored. The text functions show words from the raw text, so PII written inside a text column will be shown; `screen_pii` masks whole values only.

| Function | What it shows and returns |
| --- | --- |
| `text_length_summary(df, columns)` | Shows (in display form, starting with a `column` column) and returns one row per text column, indexed by column name: `n` (non-missing values), `n_unique`, then the min, median, mean and max of each value's length in characters (`chars_min`, `chars_median`, `chars_mean`, `chars_max`) and in words (`words_min`, `words_median`, `words_mean`, `words_max`). Words are the pieces between spaces, so several spaces in a row add no words. A text column with no values has `n` 0 and missing statistics. The polars version is plain polars on all rows. |
