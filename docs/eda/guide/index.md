# EDA reading guide

How to read what each public EDA function shows, so that running it also teaches what it measures. The [function catalogue](../functions/index.md) says exactly what each function shows and returns; the guide leaves that to the catalogue and says how to read it.

Each function has one entry, on the page of its topic module, in four parts:

- **What it is**: what the function measures or draws, and the question it answers.
- **What to look for**: what in the result deserves attention, what it would mean, and which function to run next.
- **Traps**: the ways the result can mislead.
- **Read more**: Wikipedia first, then the documentation of the library the function calls; or `No further reading.`

A link to the function's catalogue entry closes the four parts. Anything after it is the owner's own notes. Examples come from the customer-churn demo data (see [the EDA index](../index.md#demo-data)).

## [`pii`](pii.md)

- [`screen_pii`](pii.md#screen_pii): hiding the PII columns, and the PII the screen cannot find.

## [`overview`](overview.md)

- [`overview`](overview.md#overview): reading the first look at a dataset, and what it cannot see.
- [`duplicate_keys`](overview.md#duplicate_keys): telling repeated rows from different rows that share a key.
- [`guess_column_kinds`](overview.md#guess_column_kinds): checking each guessed kind, and when to overrule one.
- [`settings_from_guess`](overview.md#settings_from_guess): telling a guessed setting from a named one, and what an empty list means.
- [`downcast`](overview.md#downcast): what the memory saved comes from, and why floats are left alone.
- [`quick_models_data`](overview.md#quick_models_data): which columns the quick models see, and what the masked PII columns do there.

## [`findings`](findings.md)

- [`findings`](findings.md#findings): what each data check looks for, and what moving its threshold does.

## [`missing`](missing.md)

- [`missing_summary`](missing.md#missing_summary): finding sentinels, and why missing values are rarely random.
- [`top_missing_together`](missing.md#top_missing_together): finding columns missing for the same reason, such as a failed join.

## [`summaries`](summaries.md)

- [`numeric_summary`](summaries.md#numeric_summary): spotting sentinels, constant columns, long tails and outliers in the statistics.
- [`categorical_summary`](summaries.md#categorical_summary): spotting constant columns, keys, too many levels and long lists of rare levels.
- [`level_counts`](summaries.md#level_counts): reading what each column really holds, and what `(other)` hides.
- [`cross_table`](summaries.md#cross_table): what a cell means for each choice of `percent`.
- [`similar_levels`](summaries.md#similar_levels): finding one level written several ways, and the spellings it misses.

## [`correlations`](correlations.md)

- [`top_correlations`](correlations.md#top_correlations): what Pearson and Spearman correlation measure, when to read which, and the pairs both miss.
- [`plot_correlation_heatmap`](correlations.md#plot_correlation_heatmap): reading every pair of numeric columns at once, with columns that go together side by side.
- [`top_associations`](correlations.md#top_associations): what Cramér's V on levels measures, for columns of any kind, why it has no sign and rises with the number of levels, and how to read a pair's strongest pair of levels.
- [`plot_association_heatmap`](correlations.md#plot_association_heatmap): reading every pair of categorical and numeric columns at once, with columns that go together side by side.

## [`distributions`](distributions.md)

- [`plot_numeric_distributions`](distributions.md#plot_numeric_distributions): reading a histogram's shape: tails, spikes and peaks.
- [`plot_categorical_distributions`](distributions.md#plot_categorical_distributions): reading the most frequent levels, and what the bars leave out.

## [`dates`](dates.md)

- [`date_summary`](dates.md#date_summary): confirming each date column's range, missing dates and times of day, and spotting sentinel dates.
- [`plot_counts_over_time`](dates.md#plot_counts_over_time): reading gaps, spikes and trends, and how the period changes them.
- [`plot_target_rate_over_time`](dates.md#plot_target_rate_over_time): reading a trend, a step or a late drop in the target rate, and when to validate by time.
- [`calendar_counts`](dates.md#calendar_counts): reading weekday patterns, seasons and gaps between years, and the rows a percent is of.
- [`days_between`](dates.md#days_between): reading how often and how long after they are made rows are updated, and what a second date before the first means.

## [`target`](target.md)

- [`target_summary`](target.md#target_summary): reading the baseline, and what an uneven target means for every later target rate.
- [`plot_numeric_by_target`](target.md#plot_numeric_by_target): comparing the classes' violins, one numeric feature at a time.
- [`target_rate_table`](target.md#target_rate_table): reading each level's target rate against the baseline and beside its `n`.
- [`target_rate_by_segment`](target.md#target_rate_by_segment): spotting features that work together, segment by segment.
- [`plot_target_rate_by_segment`](target.md#plot_target_rate_by_segment): reading the heatmap's colours against the baseline.
- [`rank_features`](target.md#rank_features): what Cramér's V, AUC and information value measure, and when a strong score is suspect.
- [`woe_table`](target.md#woe_table): what weight of evidence and information value mean, and checking a level by hand.

## [`text`](text.md)

- [`text_length_summary`](text.md#text_length_summary): finding sentinels, templates and defaults from how long values are.
- [`top_ngrams`](text.md#top_ngrams): what the text says most often.
- [`top_tfidf`](text.md#top_tfidf): how a TF-IDF weight differs from a count, and when to read it.
- [`nmf_topics`](text.md#nmf_topics): what a topic is, and naming it from its n-grams.
