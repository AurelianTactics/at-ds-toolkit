# `missing`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `missing_summary`

**What it is**

Counts the missing values of each column, as a number and as a percent of all rows, worst first. The sentinels named in `na_values`, such as `-999` or `""`, count as missing too. It answers "how much of each column is absent?"

**What to look for**

- A column that grows once its sentinel is named. In the demo data, naming `[-999, ""]` takes `income` from 140 missing to 335, and `plan` from none to 419.
- A column missing in most rows: is it worth keeping?
- Columns with nearly the same count: perhaps missing in the same rows, from one cause.
- Whether being missing goes with the target: `target_rate_table` shows missing values as a `(missing)` level.

**Traps**

- An unnamed sentinel looks present. `level_counts` shows `-999` as `income`'s most frequent value, a sign worth following.
- A column with no missing values is not in the table.
- Missing values are rarely random. The rows with gaps can differ from the rest, so dropping or filling them can bias what follows.

**Read more**

- [Wikipedia: Missing data](https://en.wikipedia.org/wiki/Missing_data), on why values go missing.
- [pandas: Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)
- [polars: Missing data](https://docs.pola.rs/user-guide/expressions/missing-data/), on missing values and NaN in polars.

What it shows and returns: [`missing_summary` in the function catalogue](../functions/missing.md#missing_summary).
