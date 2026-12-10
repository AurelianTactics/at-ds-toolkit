# `summaries`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `numeric_summary`

**What it is**

The usual statistics of each numeric column [summary statistics]: how many values it has, their mean and spread [standard deviation], the minimum, percentiles and maximum, then how many are zero and how many are distinct, how lopsided the values are [skewness] and how many are outliers, far outside the middle half of the values [Tukey's fences]. It answers "what range does each number take, and is it plausible?"

**What to look for**

- A minimum or maximum that cannot be real: the mark of a sentinel. In the demo data `income`'s minimum is `-999`, and with `percentiles=[0.01, 0.99]` its 1% percentile is `-999` too: many rows, not one stray value. `level_counts` counts them (195); name it in `missing_summary`'s `na_values`.
- A `count` below the row count: missing values.
- An `n_unique` of 1: a constant column, such as `data_version`.
- A mean far from the median (`50%`): a skewed column, such as `income`. `plot_numeric_distributions` shows its shape.
- A `skew` far from 0 (beyond 1 either way, as a rule of thumb): a long tail, of large values above 0 and of small ones below. `income` (2.03) and `tenure_months` (1.42) have long tails of large values.
- Many `n_outliers`: a long tail, or a sentinel at the end of the range. `income`'s 243 hold its `-999`s at the bottom and its long tail at the top.
- The mean of a 0/1 column is its share of ones: `churned`'s 0.232 is the target rate of all rows.

**Traps**

- A sentinel counts as a real value: `income`'s `-999`s set its minimum and pull its mean down.
- A few extreme values swing the mean and standard deviation; the median and percentiles hold.
- The outlier rule marks many values of a skewed column that are not errors: `tenure_months`' 247 outliers are real tenures in its long tail. Read `n_outliers` beside `skew`.
- When most values are one value, the interquartile range is 0 and every other value is an outlier: `churned` (0/1) has 1,159, its ones.
- 1.5 interquartile ranges is a rule of thumb: a larger multiple would mark fewer values, a smaller one more.

**Read more**

- [Wikipedia: Summary statistics](https://en.wikipedia.org/wiki/Summary_statistics)
- [Wikipedia: Percentile](https://en.wikipedia.org/wiki/Percentile)
- [Wikipedia: Skewness](https://en.wikipedia.org/wiki/Skewness)
- [Wikipedia: Outlier, Tukey's fences](https://en.wikipedia.org/wiki/Outlier#Tukey's_fences)
- [pandas: `DataFrame.describe`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html), whose statistics both versions give.

What it shows and returns: [`numeric_summary` in the function catalogue](../functions/summaries.md#numeric_summary).

## `categorical_summary`

**What it is**

For each categorical column: how many distinct values it has, its most frequent value [the mode], that value's percent of all rows, and how many of its levels are rare, each held by less than `rare_pct` percent of rows (1% by default). It answers "how many levels does each column have, and does one of them dominate?"

**What to look for**

- An `n_unique` of 1: a constant column, such as `country` (`US` in every row).
- A `top_pct` near 100: a nearly constant column, such as `account_type` (99.34% `personal`). Who are the few other rows?
- An `n_unique` near the row count: a key or a PII column, not a feature, such as `customer_id` (4,984).
- More levels than the column should have: `referral_source` has 21, which `similar_levels` shows are 5 written several ways. `job_title` has 787; `level_counts` shows how the rows spread over them.
- A large `n_rare`: a long list of rare levels. 774 of `job_title`'s 787 levels each hold under 1% of rows. In a key or PII column, such as `customer_id`, every level is rare.

**Traps**

- `top_pct` is a percent of all rows, missing values included.
- On a tie, `top` is the value that sorts first as text, so another value may be as frequent.
- A sentinel is a value like any other: `plan`'s `""` is one of its 4 distinct values.
- With fewer than 100 rows no level holds under 1% of them, so `n_rare` is 0 at the default: raise `rare_pct` on small data. 1% is a rule of thumb; a larger `rare_pct` counts more levels as rare.

**Read more**

- [Wikipedia: Categorical variable](https://en.wikipedia.org/wiki/Categorical_variable)
- [Wikipedia: Mode (statistics)](https://en.wikipedia.org/wiki/Mode_(statistics))
- [pandas: `Series.value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html)

What it shows and returns: [`categorical_summary` in the function catalogue](../functions/summaries.md#categorical_summary).

## `level_counts`

**What it is**

The counts of each column's levels [a frequency table]: its `top_n` most frequent values, then `(other)`, all its remaining values taken together, then `(missing)`, its missing values. Each count comes with its percent of all rows. It answers "what does each column actually hold?"

**What to look for**

- A sentinel among the frequent values: `-999` is `income`'s most frequent value (195 rows), `plan` has a `""` level (419), `support_note` has `none` (195). Name them in `missing_summary`'s `na_values`.
- A large `(other)`: the column has many levels beyond the top ones, such as `job_title`'s 58% of rows. Raise `top_n`, or group its levels.
- One level written several ways, such as `Friend`, `friend` and `Friend `: run `similar_levels`.
- The size of `(missing)`, which is never cut off.

**Traps**

- `(other)` is one row for many levels, perhaps hundreds.
- `(missing)` holds only values already missing: `level_counts` takes no `na_values`, so `-999` is a level of its own.
- A numeric column's levels are single values, not ranges, so with many values each holds few rows. `cross_table` buckets them.
- `pct` is a percent of all rows, missing values included.

**Read more**

- [Wikipedia: Frequency (statistics)](https://en.wikipedia.org/wiki/Frequency_(statistics))
- [pandas: `Series.value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html)
- [polars: `Series.value_counts`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.value_counts.html)

What it shows and returns: [`level_counts` in the function catalogue](../functions/summaries.md#level_counts).

## `cross_table`

**What it is**

The cross table of two columns [a contingency table]: one row per level of `row`, one column per level of `column`, and in each cell the rows at that pair of levels. It answers "does the spread of one column change from one level of the other to the next?"

**What to look for**

- What a cell means, which `percent` sets. With `"row"`, the default, each row adds up to 100: in the demo data, `cross_table(df, "plan", "churned")` shows 30.2% of `basic` customers churned, against about 17% on `standard` and `premium`. With `"column"`, each column does: 59.4% of churned customers are on `basic`. With `"all"` the whole table does; with `None` the cells are counts.
- `(other)`, all levels beyond `top_n` taken together, and `(missing)`, the rows with no value.

**Traps**

- A row percent and a column percent are different claims. Check `percent` before reading a cell.
- A row percent over few rows swings by chance.
- A numeric column is cut into equal-frequency buckets, and a sentinel joins the lowest: `income`'s first is `(-999.001, 19090.0]`.
- A sentinel is a level of its own, such as `plan`'s `""`.

**Read more**

- [Wikipedia: Contingency table](https://en.wikipedia.org/wiki/Contingency_table)
- [pandas: `qcut`](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html), which makes the buckets of a numeric column.

What it shows and returns: [`cross_table` in the function catalogue](../functions/summaries.md#cross_table).

## `similar_levels`

**What it is**

Finds the levels of a categorical column that are the same thing written differently. Each level is reduced to a shared form (lowercased, each run of characters that are not letters or digits made one space, the ends trimmed), and the levels that share a form are listed together as a group. It answers "which levels should be merged before anything is counted?"

The groups with the most rows come first, across all columns, so a level written two ways on thousands of rows is at the top. The table stops at `n` rows (100 by default), keeping whole groups, and a printed line such as `44 of 605 groups of similar levels are shown, the largest first.` says how many were left out. The groups left out are the smallest; raise `n` to see them, or name one column with `columns`.

**What to look for**

- A large level with small variants. In the demo data `referral_source`'s 21 levels come down to 5: `Web Search` (1,366 rows) also appears as `web_search`, `web-search`, `web search`, `WEB SEARCH` and `Web Search `. Until they are merged, every count and target rate splits them.
- Columns you did not expect. An unscreened `phone` has 600 groups, such as `(212) 555-0162` and `212-555-0162`: the line says `44 of 605 groups` are shown, after `referral_source`'s 5. Run `screen_pii` first.
- The printed line. A count of groups far above what a column should hold points at a name-like or ID-like column; `findings` gives each column's count of groups.

**Traps**

- It catches case, spaces and punctuation only: `E-mail` and `email` do not match, and nor do typos, abbreviations or synonyms. Read `level_counts` for those.
- A table with no rows is not proof that the levels are clean.
- It only reports: merging the levels is up to you.

**Read more**

- [Wikipedia: Data cleansing](https://en.wikipedia.org/wiki/Data_cleansing)
- [Wikipedia: Approximate string matching](https://en.wikipedia.org/wiki/Approximate_string_matching), the fuzzier matching this does not do.

What it shows and returns: [`similar_levels` in the function catalogue](../functions/summaries.md#similar_levels).
