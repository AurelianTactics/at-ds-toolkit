# `missing`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `missing_summary`

**What it is**

Counts the missing values of each column, as a number and as a percent of all rows, worst first. The sentinels named in `na_values`, such as `-999` or `""`, count as missing too. It answers "how much of each column is absent?"

**What to look for**

- A column that grows once its sentinel is named. In the demo data, naming `[-999, ""]` takes `income` from 140 missing to 335, and `plan` from none to 419.
- A column missing in most rows: is it worth keeping?
- Columns with nearly the same count: perhaps missing in the same rows, from one cause. `top_missing_together` checks.
- Whether being missing goes with the target: `target_rate_table` shows missing values as a `(missing)` level.

**Traps**

- An unnamed sentinel looks present. `level_counts` shows `-999` as `income`'s most frequent value, a sign worth following.
- A column with no missing values is not in the table.
- Missing values are rarely random: the rows with gaps can differ from the rest, so dropping or filling them can bias what follows.

**Read more**

- [Wikipedia: Missing data](https://en.wikipedia.org/wiki/Missing_data), on why values go missing.
- [pandas: Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)
- [polars: Missing data](https://docs.pola.rs/user-guide/expressions/missing-data/)

What it shows and returns: [`missing_summary` in the function catalogue](../functions/missing.md#missing_summary).

## `top_missing_together`

**What it is**

Ranks the pairs of columns by how closely their missing rows match. Each column becomes 1 where its value is missing and 0 where it is present, and the pair's correlation is the Pearson correlation of those 0s and 1s: 1 when the two are missing in exactly the same rows, -1 when one is missing exactly where the other is present, near 0 when the gaps have nothing to do with each other. It answers "which columns are missing for the same reason?"

**What to look for**

- A pair near 1: two columns that arrive, or fail, together, which usually points at a failed join or a second source system. In the demo data, `device_os` and `app_version` are missing in the same 1,008 rows, a correlation of 1; the next pair is near 0.03.
- A pair near -1: one column is filled where the other is not, such as an old and a new field for the same thing, or two systems that each record half the rows.
- Several columns that pair strongly with one another: a block of columns from one source. Then ask whether those rows differ from the rest: `target_rate_table` shows the missing values as a `(missing)` level.

**Traps**

- Read `n_both_missing` beside the correlation: two columns each missing in 3 rows of 5,000 can match perfectly by chance or from one bad batch.
- An unnamed sentinel looks present, so a pair can be missed. Pass the same `na_values` as to `missing_summary`.
- A column with no missing values, or with every value missing, is not in the table: its gaps cannot vary, so they cannot match another column's.
- A strong pair says the gaps share a cause, not what the cause is.

**Read more**

- [Wikipedia: Phi coefficient](https://en.wikipedia.org/wiki/Phi_coefficient): the Pearson correlation of two 0/1 columns.
- [Wikipedia: Missing data](https://en.wikipedia.org/wiki/Missing_data), on why values go missing, and missing at random or not.
- [pandas: `DataFrame.isna`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.isna.html)
- [polars: `Series.is_null`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.is_null.html)

What it shows and returns: [`top_missing_together` in the function catalogue](../functions/missing.md#top_missing_together).
