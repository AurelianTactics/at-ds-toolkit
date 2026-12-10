# EDA function catalogue

Every public EDA function, grouped by topic module. Each one is in both packages, in the topic module of the same name: `src/at_ds_toolkit/eda/pandas_eda/<topic>.py` and `src/at_ds_toolkit/eda/polars_eda/<topic>.py`. Call them through the package:

```python
from at_ds_toolkit.eda import pandas_eda as eda   # or: polars_eda as eda
```

The polars versions return their summaries as pandas DataFrames; the two exceptions are `screen_pii` and `downcast`, which return the screened or downcast dataset as a polars DataFrame. For the rules and the steps for adding a function, see the [EDA index](../index.md).

**Display form.** Snowflake's table widget does not show a DataFrame's index. So a function below that shows its table "in display form" shows it with its index turned into plain columns, first (an index of column names becomes a `column` column, a named index keeps its names, such as `feature` and `level`; a plain 0..n index is left alone), with two-level column headers flattened to `segment | statistic` (such as `female | n`), and with every float rounded to 3 decimals. The table it returns is unchanged: it keeps its index and full precision.

**Shown whole.** A function below that shows a table shows it whole: every row and every column, whatever pandas' display limits (`display.max_rows`, `display.max_columns`) are set to. The limits are lifted for that table only, and are as they were after the call. The limits still apply to the frames you display yourself.

**Reserved labels.** The toolkit names some levels and column groups itself: `(all)`, `(all rows)`, `(other)`, `(missing)` and `(rows)`. A real value with the same text would merge with them, so every function that turns a column into levels or segments (such as `level_counts`, `cross_table`, `top_associations`, the target tables and the quick models) raises a `ValueError` naming the column and the value when a categorical column holds one of these texts. Rename the value first. `findings` does not raise: it reports each such value as a `reserved label` finding and leaves the column out of its data checks on the target.

Each topic module has one page, with one entry per function: its signature, then what it shows and returns.

## [`pii`](pii.md)

- [`screen_pii`](pii.md#screen_pii): the dataset with its PII columns masked or cleared, sharing the columns it did not screen, and the other columns that look like PII.

## [`overview`](overview.md)

- [`overview`](overview.md#overview): the dataset's size, dtypes, non-missing counts, memory use and duplicate rows.
- [`duplicate_keys`](overview.md#duplicate_keys): the key values that more than one row has.
- [`guess_column_kinds`](overview.md#guess_column_kinds): one kind per column (numeric, categorical, date, text or key), with the reason for it.
- [`settings_from_guess`](overview.md#settings_from_guess): the text columns, the keys and the date columns to use, each from the guess unless named, with one printed line per setting.
- [`downcast`](overview.md#downcast): the dataset in smaller dtypes that hold exactly the same values, sharing the columns it did not downcast, and the memory before and after.
- [`quick_models_data`](overview.md#quick_models_data): the data the quick models run on, without the keys and date columns, and without the PII columns when asked.

## [`findings`](findings.md)

- [`findings`](findings.md#findings): one long table of what deserves attention first, from data checks against the target, on single columns and on pairs of columns.

## [`missing`](missing.md)

- [`missing_summary`](missing.md#missing_summary): the count and percent of missing values of each column, sentinels included.
- [`top_missing_together`](missing.md#top_missing_together): the pairs of columns most often missing in the same rows.

## [`summaries`](summaries.md)

- [`numeric_summary`](summaries.md#numeric_summary): the `describe` statistics of each numeric column, with zeros, distinct values, skew and outliers.
- [`categorical_summary`](summaries.md#categorical_summary): the distinct values, most frequent value and rare levels of each categorical column.
- [`level_counts`](summaries.md#level_counts): the counts of each column's most frequent levels.
- [`cross_table`](summaries.md#cross_table): the cross table of two columns, as percents or counts.
- [`similar_levels`](summaries.md#similar_levels): the levels of a categorical column that are the same thing written differently.

## [`correlations`](correlations.md)

- [`top_correlations`](correlations.md#top_correlations): the most strongly correlated pairs of numeric columns.
- [`plot_correlation_heatmap`](correlations.md#plot_correlation_heatmap): the correlations of the numeric columns as a heatmap.
- [`top_associations`](correlations.md#top_associations): the most strongly associated pairs of categorical and numeric columns, by Cramér's V on their levels, each with its numbers of levels and its strongest pair of levels.
- [`plot_association_heatmap`](correlations.md#plot_association_heatmap): the associations of the categorical and numeric columns as a heatmap.

## [`distributions`](distributions.md)

- [`plot_numeric_distributions`](distributions.md#plot_numeric_distributions): a histogram of each numeric column.
- [`plot_categorical_distributions`](distributions.md#plot_categorical_distributions): a bar plot of each categorical column's most frequent values.

## [`dates`](dates.md)

- [`date_summary`](dates.md#date_summary): one row per date column, with its count, percent missing, the `describe` statistics, span, distinct days and whether it holds times of day.
- [`plot_counts_over_time`](dates.md#plot_counts_over_time): the number of rows in each period of a date column, as a line plot and a table.
- [`plot_target_rate_over_time`](dates.md#plot_target_rate_over_time): the target rate and the rows in each period of a date column, as a line over the baseline, bars, and a table.
- [`calendar_counts`](dates.md#calendar_counts): each date column's rows by day of the week, by month of the year and by year, every level listed.
- [`days_between`](dates.md#days_between): how far a second date column is from a first, in fixed buckets of whole days, with a missing second date counted on its own.

## [`target`](target.md)

- [`target_summary`](target.md#target_summary): the rows of each class of the target, and the baseline target rate.
- [`plot_numeric_by_target`](target.md#plot_numeric_by_target): a violin plot of each numeric feature per class of the target, and its mean and median per class.
- [`target_rate_table`](target.md#target_rate_table): the target rate of each level of each feature.
- [`target_rate_by_segment`](target.md#target_rate_by_segment): the target rate table, split by the levels of a segment.
- [`plot_target_rate_by_segment`](target.md#plot_target_rate_by_segment): the target rate by segment as one heatmap per feature.
- [`rank_features`](target.md#rank_features): each feature scored against the target, by Cramér's V, AUC and information value.
- [`woe_table`](target.md#woe_table): the weight of evidence of each level of each feature, and its part of the information value.

## [`text`](text.md)

- [`text_length_summary`](text.md#text_length_summary): the length of each text column's values, in characters and in words.
- [`top_ngrams`](text.md#top_ngrams): the most frequent n-grams of each text column.
- [`top_tfidf`](text.md#top_tfidf): the n-grams of each text column with the highest mean TF-IDF weight.
- [`nmf_topics`](text.md#nmf_topics): the topics of each text column, found by NMF.
