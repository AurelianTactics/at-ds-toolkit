# `text`

Part of the [function catalogue](index.md), which states the rules these entries share.

Text columns are named by the caller, in `columns`: a column that is not in the data, or does not hold strings, raises `ValueError`; a column named twice is summarised once. Missing values are ignored. The text functions show words from the raw text, so PII written inside a text column will be shown; `screen_pii` masks whole values only.

## `text_length_summary`

```python
text_length_summary(df, columns)
```

Shows (whole, in display form, starting with a `column` column) and returns one row per text column, indexed by column name: `n` (non-missing values), `n_unique`, then the min, median, mean and max of each value's length in characters (`chars_min`, `chars_median`, `chars_mean`, `chars_max`) and in words (`words_min`, `words_median`, `words_mean`, `words_max`).

Words are the pieces between spaces, so several spaces in a row add no words. A text column with no values has `n` 0 and missing statistics.

The polars version is plain polars on all rows.

How to read it: [`text_length_summary` in the reading guide](../guide/text.md#text_length_summary).

## `top_ngrams`

```python
top_ngrams(df, columns, n=1, top_n=20, stop_words="english")
```

Shows (whole, rounded, with no index column added) and returns the most frequent n-grams of each text column: one long table with a plain 0..n index: `column`, `ngram`, `n` (times it appears, each time in a row counting) and `pct_rows` (percent of the column's non-missing rows that contain it).

Words are split by scikit-learn's default rule (lowercased, runs of two or more letters or digits); stop words (`"english"`, scikit-learn's list; `None`; or a list of words) are removed before the n-grams of exactly `n` words are formed.

Per text column, in the order given, its `top_n` n-grams by `n`, most first; ties go to the n-gram that sorts first as text. A text column with no words left (all missing, or only stop words) adds no rows.

The polars version takes `max_rows=100_000`: larger data is reduced to a seeded random sample of rows, and `(sample of N of M rows)` is printed.

How to read it: [`top_ngrams` in the reading guide](../guide/text.md#top_ngrams).

## `top_tfidf`

```python
top_tfidf(df, columns, n=1, top_n=20, stop_words="english")
```

Shows (whole, rounded, with no index column added) and returns the n-grams of each text column with the highest `tfidf_mean`: the mean over the column's non-missing rows of scikit-learn's default TF-IDF weight, so n-grams that mark out some rows rank above those found in nearly all of them.

One long table with a plain 0..n index: `column`, `ngram`, `tfidf_mean`. N-grams, stop words, `top_n`, ties and text columns with no words left as in `top_ngrams`; highest first.

The polars version takes `max_rows=100_000`, as `top_ngrams` does.

How to read it: [`top_tfidf` in the reading guide](../guide/text.md#top_tfidf).

## `nmf_topics`

```python
nmf_topics(df, columns, n_topics=10, top_n=10, n=1, stop_words="english")
```

Shows (whole, rounded, with no index column added) and returns the topics of each text column: per column, its non-missing rows get scikit-learn's default TF-IDF weights, leaving out n-grams found in fewer than 2 rows or in more than 95% of rows, and scikit-learn's NMF splits them into `n_topics` topics, from an SVD start with a fixed seed, so the same data always gives the same topics.

One long table with a plain 0..n index, one row per topic: `column`, `topic` (1 to `n_topics`), `ngrams` (the topic's `top_n` strongest n-grams, strongest first, joined by `, `; an n-gram with no weight in the topic is not listed), `n_rows` and `pct_rows` (the non-missing rows whose strongest topic it is, and their percent). A row with no weight on any topic belongs to none. Returns the topics only, not each row's topic.

N-grams and stop words as in `top_ngrams`.

A text column with fewer non-missing rows, or fewer n-grams left, than `n_topics` raises `ValueError` naming it.

The polars version takes `max_rows=100_000`, as `top_ngrams` does.

How to read it: [`nmf_topics` in the reading guide](../guide/text.md#nmf_topics).
