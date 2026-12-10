# `findings`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `findings`

```python
findings(df, target=None, leakage_auc=0.95, leakage_cramers_v=0.9, min_level_rows=100, level_ratio=2,
         top_n=10, n_buckets=10, near_constant_pct=99, mostly_missing_pct=50, sentinels=None, max_distinct=10,
         min_correlation=0.9, min_missing_together=0.9)
```

Shows (whole, in display form, with no index column added, every `detail` whole) and returns one long table of findings with a plain 0..n index: `column`, `check` (the data check that found it) and `detail`. Rows come in the order of the data checks below, then in column order (a pair by its first column, then its second):

- `possible leakage` (with a `target` only): a feature's `auc` is `leakage_auc` or more, or 1 - `leakage_auc` or less, or its `cramers_v` is `leakage_cramers_v` or more, each scored as [`rank_features`](target.md#rank_features) scores it. The `detail` gives each score that set it off, with its threshold, such as `cramers_v 1.0 (0.9 or more)`.
- `level far from baseline` (with a `target` only): a feature has a level of [`target_rate_table`](target.md#target_rate_table), formed with `top_n` and `n_buckets` (`(other)` and `(missing)` included), of `min_level_rows` rows or more whose target rate is `level_ratio` times the baseline or more, or the baseline divided by `level_ratio` or less. One row per feature: the `detail` names the far level farthest from the baseline as a ratio (its rate over the baseline, or the baseline over its rate, whichever is larger, so a rate of 0 is the farthest; the first in level order on a tie), with its target rate, the baseline and its rows, and says how many more levels qualify, such as `level '(missing)' has a target rate of 0.0 against a baseline of 0.232, in 3,841 of 5,000 rows (76.8%); 4 more levels qualify`. A target with a single class has no far level.
- `reserved label`: a categorical column holds a value whose text is one of the [reserved labels](index.md), `(all)`, `(all rows)`, `(other)`, `(missing)` or `(rows)`. One row per label held, in that order, such as `value '(other)' in 2 of 10 rows (20.0%) is one of the toolkit's own labels: rename it, or every function that forms levels of this column raises a ValueError`. With a `target`, the column is left out of the two data checks on the target, which would raise on it.
- `constant`: the column has a single distinct non-missing value.
- `near constant`: the column's most frequent value fills `near_constant_pct` percent of all rows or more (ties go to the value that sorts first as text). A constant column is not reported here as well.
- `mostly missing`: `mostly_missing_pct` percent of the column's rows or more are missing (null or NaN).
- `possible sentinel`: the column holds a value from `sentinels` (None for the default: `-999`, `9999`, `""`, `NA`, `null`, `none`, `?` and `unknown`). A number counts only in a numeric column, and only when it is the column's smallest or largest value. Text counts in a categorical column that is not boolean, compared with spaces at the ends removed and in lower case. One row per matching value, as written, most rows first.
- `few distinct values`: a numeric column has 3 to `max_distinct` distinct values. The `detail` gives the line of code, in the package's own library, that would treat it as a categorical column.
- `similar levels`: a categorical column has at least one group of similar levels, as [`similar_levels`](summaries.md#similar_levels) finds them. The `detail` gives the number of groups.
- `duplicate column`: the column holds the same values, and is missing in the same rows, as an earlier column of the same kind (numeric with numeric, categorical with categorical, date with date). The `detail` names the first such earlier column. A column with every value missing is left out.
- `strong correlation`: a pair of numeric columns has a Pearson correlation of `min_correlation` or more, either sign, as [`top_correlations`](correlations.md#top_correlations) computes it. `column` is the first of the pair; the `detail` names the second and gives the value.
- `missing together`: a pair of columns whose missing rows have a correlation of `min_missing_together` or more, positive only, as [`top_missing_together`](missing.md#top_missing_together) computes it. `column` is the first of the pair; the `detail` names the second and gives the value and the rows where both are missing.

Each `detail` gives the numbers behind the finding (the value, its rows, its percent of all rows), such as `value -999.0 in 195 of 5,000 rows (3.9%)` or `correlation 1.0 with 'app_version', both missing in 1,008 of 5,000 rows (20.2%)`, with numbers rounded to 3 decimals, percents to 1 and a date at midnight written as its day (such as `2024-01-01`), so the text is the same in both packages; only the line of code differs.

`target` follows the rules of [`target_rate_table`](target.md#target_rate_table): a binary 0/1 or True/False column, or a ValueError naming it; rows with a missing target are left out of the two data checks on the target, and the target is never reported as a feature. With no `target`, those two data checks are skipped and a line printed before the table says so.

When nothing is found it prints `No findings.` and returns the empty table. Only reports: `df` is not changed.

How to read it: [`findings` in the reading guide](../guide/findings.md#findings).
