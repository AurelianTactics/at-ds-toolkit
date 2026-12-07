# `findings`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `findings`

```python
findings(df, near_constant_pct=99, mostly_missing_pct=50, sentinels=None, max_distinct=10, min_correlation=0.9, min_missing_together=0.9)
```

Shows (in display form, with no index column added, every `detail` whole) and returns one long table of findings with a plain 0..n index: `column`, `check` and `detail`. Rows come in the order of the checks below, then in column order (a pair by its first column, then its second):

- `constant`: the column has a single distinct non-missing value.
- `near constant`: the column's most frequent value fills `near_constant_pct` percent of all rows or more (ties go to the value that sorts first as text). A constant column is not reported here as well.
- `mostly missing`: `mostly_missing_pct` percent of the column's rows or more are missing (null or NaN).
- `possible sentinel`: the column holds a value from `sentinels` (None for the default: `-999`, `9999`, `""`, `NA`, `null`, `none`, `?` and `unknown`). A number counts only in a numeric column, and only when it is the column's smallest or largest value. Text counts in a categorical column that is not boolean, compared with spaces at the ends removed and in lower case. One row per matching value, as written, most rows first.
- `few distinct values`: a numeric column has 3 to `max_distinct` distinct values. The `detail` gives the line of code, in the package's own library, that would treat it as a categorical column.
- `similar levels`: a categorical column has at least one group of similar levels, as [`similar_levels`](summaries.md#similar_levels) finds them. The `detail` gives the number of groups.
- `duplicate column`: the column holds the same values, and is missing in the same rows, as an earlier column of the same kind (numeric with numeric, categorical with categorical, date with date). The `detail` names the first such earlier column. A column with every value missing is left out.
- `strong correlation`: a pair of numeric columns has a Pearson correlation of `min_correlation` or more, either sign, as [`top_correlations`](correlations.md#top_correlations) computes it. `column` is the first of the pair; the `detail` names the second and gives the value.
- `missing together`: a pair of columns whose missing rows have a correlation of `min_missing_together` or more, positive only, as [`top_missing_together`](missing.md#top_missing_together) computes it. `column` is the first of the pair; the `detail` names the second and gives the value and the rows where both are missing.

Each `detail` gives the numbers behind the finding (the value, its rows, its percent of all rows), such as `value -999.0 in 195 of 5,000 rows (3.9%)` or `correlation 1.0 with 'app_version', both missing in 1,008 of 5,000 rows (20.2%)`, with numbers rounded to 3 decimals and percents to 1, so the text is the same in both packages; only the line of code differs.

When nothing is found it prints `No findings.` and returns the empty table. Only reports: `df` is not changed.

How to read it: [`findings` in the reading guide](../guide/findings.md#findings).
