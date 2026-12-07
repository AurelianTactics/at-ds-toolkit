# `distributions`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `plot_numeric_distributions`

**What it is**

Draws a histogram of each numeric column: its values grouped into ranges, with a bar for the number of rows in each. It answers "what shape does each numeric column have, and where do its values lie?"

**What to look for**

- A long tail to one side [skew]: half of `income` is below 47,100, yet it runs out to about 393,000.
- A spike at one value, apart from the rest: often a sentinel. `income`'s `-999`s are a bar of 195 rows at the far left; name it in `missing_summary`'s `na_values`.
- A pile-up at the highest or lowest value: a cap or a floor. `tenure_months` has 88 rows at 72, its highest value.
- More than one peak: rows from groups that differ. `plot_numeric_by_target` shows whether the classes do.

**Traps**

- The width of the bars shapes the picture: a narrow spike can merge into its neighbours. `level_counts` gives exact counts.
- Missing values are left out; `missing_summary` counts them.
- A 0/1 column such as `churned` is drawn as two bars; `level_counts` reads it better.
- The polars version draws a sample of large data (said in each title) and can miss a rare value; see the catalogue.

**Read more**

- [Wikipedia: Histogram](https://en.wikipedia.org/wiki/Histogram)
- [Wikipedia: Skewness](https://en.wikipedia.org/wiki/Skewness)
- [Wikipedia: Multimodal distribution](https://en.wikipedia.org/wiki/Multimodal_distribution)
- [seaborn: `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html)

What it shows and returns: [`plot_numeric_distributions` in the function catalogue](../functions/distributions.md#plot_numeric_distributions).

## `plot_categorical_distributions`

**What it is**

Draws a bar plot of each categorical column's most frequent levels, one bar per level, as long as its count of rows. It answers "which levels does each categorical column have, and how common is each?"

**What to look for**

- One level with nearly every row: the column says little. `account_type` is `personal` in 4,967 of 5,000 rows.
- One level written several ways, as separate bars: `referral_source` has `Web Search`, `web_search` and `web-search`. `similar_levels` finds them all.
- A sentinel drawn as a level. In the pandas demo, `plan`'s `""` is a bar of 419 rows with no name beside it.
- A level that looks like a default, such as `unknown`: `target_rate_table` shows whether its rows differ.

**Traps**

- Only the `top_n` most frequent levels are drawn: `job_title` has 787 levels and 10 bars. `level_counts` adds `(other)` for the rest.
- Missing values are not drawn: `referral_source`'s 240 have no bar. `level_counts` counts them as `(missing)`.
- Level names over 30 characters are cut short, so two levels can look alike: `job_title`'s `Senior Customer Success Analyst` and `Senior Customer Success Analyst, North America Region` both show as `Senior Customer Success Analy…`.
- Spaces at the end are invisible: `Friend` and `Friend ` look the same.

**Read more**

- [Wikipedia: Bar chart](https://en.wikipedia.org/wiki/Bar_chart)
- [pandas: `Series.value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html)
- [polars: `Series.value_counts`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.value_counts.html)

What it shows and returns: [`plot_categorical_distributions` in the function catalogue](../functions/distributions.md#plot_categorical_distributions).
