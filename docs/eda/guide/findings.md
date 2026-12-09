# `findings`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `findings`

**What it is**

One long table of findings, read right after the overview: each row is something a data check found about one column or a pair of columns, named in `check`, with the numbers behind it in `detail`. Each data check is a fixed rule, so the same data always gives the same findings. It answers "what deserves my attention before I read every summary?" With a target, two data checks come first:

- `possible leakage`: a feature predicts the target too well, with an `auc` of 0.95 or more (or 0.05 or less, the same strength the other way round) or a `cramers_v` of 0.9 or more, as `rank_features` scores it. Leakage is a feature that holds the answer, often because it is only known once the target is known, so it will not be there when the model is used. Demo: `exit_survey_score`, whose `cramers_v` is 1.0: the survey is filled in only by customers who have churned.
- `level far from baseline`: a feature has a level of 100 rows or more whose target rate is at least double or at most half the baseline, on the levels of `target_rate_table`, `(other)` and `(missing)` included. One row per feature, naming the level farthest from the baseline (as a ratio, so a rate of 0 is the farthest) and how many more qualify. It names the target rate tables to read first. Demo: `exit_survey_score`'s `(missing)` level, never churned, and the longest-tenure bucket of `tenure_months` and `tenure_years`, far below the baseline.

With no target they are skipped, and a printed line says so. Then the data checks that need no target, in table order:

- `reserved label`: a categorical column holds a value written as one of the labels the toolkit makes itself, such as `(other)` or `(missing)`. Such a value would merge with the toolkit's own level of that name, so every function that forms levels of the column raises an error until it is renamed, and the two data checks on the target leave the column out. Rename the value, then run `findings` again.
- `constant`: the column holds a single value (missing values aside). It cannot tell rows apart, so it can be dropped. Demo: `country` and `data_version`.
- `near constant`: one value fills 99% of the rows or more. The few other rows may matter, or may be noise; either way the column tells little apart. Demo: `account_type` and `is_test`.
- `mostly missing`: half of the column's rows or more are missing. Decide whether it is usable, and whether being missing means something. Demo: `exit_survey_score`, missing in 76.8% of rows.
- `possible sentinel`: the column holds a value that often stands for missing, such as `-999`, `9999` at the end of a numeric column's range, or `""`, `NA`, `null`, `none`, `?` or `unknown` in a categorical column, whatever the case or spacing. Demo: `income`'s `-999.0` and `plan`'s `""`. Pass the value as written to `missing_summary`'s `na_values`.
- `few distinct values`: a numeric column with 3 to 10 distinct values. It may be a set of levels written as numbers, such as a rating or a code; the `detail` gives the line that would make it a categorical column. Demo: `exit_survey_score`, scored 1 to 5.
- `similar levels`: a categorical column has levels that are the same thing written differently, such as `Web Search` and `web-search`. Each group splits what is one level across several; `similar_levels` lists them. Demo: `referral_source`, with 5 groups.
- `duplicate column`: the column is a copy of an earlier one, with the same values and missing in the same rows. Analysing both counts the same thing twice; keep one. Only columns of the same kind are compared, so a 0/1 integer column is not a copy of a boolean one.
- `strong correlation`: two numeric columns rise and fall together almost on a straight line, with a correlation of 0.9 or more, or -0.9 or less. One likely adds little: the same measure in other units, or one worked out from the other. Demo: `tenure_months` and `tenure_years`.
- `missing together`: two columns are missing in mostly the same rows, with a correlation of their missing rows of 0.9 or more. That usually has one cause: a failed join, a second source, a part of a form that was skipped. Demo: `device_os` and `app_version`, both missing in 1,008 rows.

**What to look for**

- A `possible leakage` finding first of all: ask where the column comes from and when its value is known, before trusting any score it gets.
- For a `level far from baseline`, read that feature's rows of `target_rate_table`: the named level, and the others the `detail` says qualify.
- Columns to drop or fix before anything else: constant columns, and sentinels to name in `missing_summary`'s `na_values`.
- A pair finding: look at the two columns side by side; `top_correlations` and `top_missing_together` show the pairs just below the threshold.
- A column with several findings, such as `exit_survey_score`, mostly missing and with few distinct values: read its summaries closely.
- Every threshold is a rule of thumb and an argument with its default shown. Lowering `near_constant_pct` or `mostly_missing_pct` finds more columns, raising them fewer; `max_distinct` sets how many distinct values a numeric column may have and still be named; `sentinels` replaces the default list with your own; raising `min_correlation` or `min_missing_together` names fewer pairs. `leakage_auc` and `leakage_cramers_v` set how good a score must be to be named, `min_level_rows` how many rows a far level needs and `level_ratio` how far its rate must be from the baseline; `top_n` and `n_buckets` form the levels as in `target_rate_table`. Move one when a dataset calls for it, such as `mostly_missing_pct=20` when every column matters.

**Traps**

- A `possible leakage` finding is a reason to ask where the column comes from, not proof of leakage: some features are just strong. And a feature can leak with a modest score, so no finding does not clear a column.
- A far level on few rows is weaker than its target rate looks: with 100 rows, a handful of rows more or fewer of the positive class moves the rate by several points. The more rows behind a level, the more its rate can be trusted. Raise `min_level_rows` to see only the levels with many rows.
- No finding is not a clean bill: the data checks only look for what they are told to. A sentinel not in the list, such as `-1` or `N/A`, is not found.
- A number sentinel counts only at the end of a column's range, so a `-999` among values below it is not named; a real value that happens to be `9999` at the top is.
- A `possible sentinel` may be a real value: `none` can be a genuine answer. The finding says where to look, not what to do.
- `near constant` and `mostly missing` count percents of all rows, missing values included.
- `strong correlation` is Pearson's: a pair that goes together along a curve can score low, and a few outliers can make a pair score high. `top_correlations(df, method="spearman")` gives the ranks' view. A strong correlation says nothing about which column causes the other.
- `duplicate column` needs every value to match: a copy in other units, such as months and years, is a strong correlation instead. `similar levels` only looks past case, spaces and punctuation, so a misspelling such as `Gogle` is not found.
- `missing together` is worked out over all rows, so two columns each missing in only a few rows can score high on a handful of them; the `detail` gives how many.
- It changes nothing. Dropping a column or naming a sentinel is up to you.

**Read more**

- [Wikipedia: Leakage (machine learning)](https://en.wikipedia.org/wiki/Leakage_(machine_learning))
- [Wikipedia: Sentinel value](https://en.wikipedia.org/wiki/Sentinel_value)
- [Wikipedia: Data cleansing](https://en.wikipedia.org/wiki/Data_cleansing)
- [Wikipedia: Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
- [Wikipedia: Missing data](https://en.wikipedia.org/wiki/Missing_data), on why columns go missing together.
- [pandas: Categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html), on treating a column as a set of levels.

What it shows and returns: [`findings` in the function catalogue](../functions/findings.md#findings).
