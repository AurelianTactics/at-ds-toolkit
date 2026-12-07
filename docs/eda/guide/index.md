# EDA reading guide

How to read what each public EDA function shows, so that running it also teaches what it measures. The [function catalogue](../functions/index.md) says exactly what each function shows and returns; the guide leaves that to the catalogue and says how to read it.

Each function has one entry, on the page of its topic module, in four parts:

- **What it is**: what the function measures or draws, and the question it answers.
- **What to look for**: what in the result deserves attention, what it would mean, and which function to run next.
- **Traps**: the ways the result can mislead.
- **Read more**: Wikipedia first, then the documentation of the library the function calls; or `No further reading.`

A link to the function's catalogue entry closes the four parts. Anything after it is the owner's own notes. Examples come from the customer-churn demo data (see [the EDA index](../index.md#demo-data)).

Entries for the other topic modules are still to be written.

## [`overview`](overview.md)

- [`overview`](overview.md#overview): reading the first look at a dataset, and what it cannot see.
- [`duplicate_keys`](overview.md#duplicate_keys): telling repeated rows from different rows that share a key.

## [`missing`](missing.md)

- [`missing_summary`](missing.md#missing_summary): finding sentinels, and why missing values are rarely random.

## [`correlations`](correlations.md)

- [`top_correlations`](correlations.md#top_correlations): what Pearson correlation measures, and the links it misses.
- [`plot_correlation_heatmap`](correlations.md#plot_correlation_heatmap): reading every pair of numeric columns at once.

## [`distributions`](distributions.md)

- [`plot_numeric_distributions`](distributions.md#plot_numeric_distributions): reading a histogram's shape: tails, spikes and peaks.
- [`plot_categorical_distributions`](distributions.md#plot_categorical_distributions): reading the most frequent levels, and what the bars leave out.

## [`dates`](dates.md)

- [`plot_counts_over_time`](dates.md#plot_counts_over_time): reading gaps, spikes and trends, and how the period changes them.
