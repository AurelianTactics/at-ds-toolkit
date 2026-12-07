# `text`

Part of the [reading guide](index.md), which explains the four parts of an entry.

A trap all four functions share: they show words from the raw text, so PII written inside a text column, such as a name or an email in a note, will be shown. `screen_pii` masks whole values only. Read the results before you share them.

## `text_length_summary`

**What it is**

Measures how long each text column's values are, in characters and in words: the shortest, median, mean and longest, with the number of values and of distinct values. It answers "what kind of writing is in this column: a word, a sentence or long notes?"

**What to look for**

- A very short minimum: often a sentinel or a form default. In the demo data `support_note`'s shortest value is 4 characters and 1 word: the sentinel `none`, 195 times.
- A very long maximum, far above the median: a pasted template, or text pasted twice. The longest demo note, 99 characters, is one sentence written twice.
- `n_unique` far below `n`: values repeat, as when notes are picked from a list, follow a template or keep a form default. The demo data has 156 distinct notes in 3,506. `level_counts` on the column shows the most repeated ones.
- Then `top_ngrams`, to see what is written.

**Traps**

- A sentinel such as `none` is a value, not missing: it counts in `n` and pulls the minimum down.
- Words are the pieces between spaces, so a word count is rough: `price/plan` is one word.
- Length says nothing about what is written: two notes of the same length can say opposite things.

**Read more**

No further reading.

What it shows and returns: [`text_length_summary` in the function catalogue](../functions/text.md#text_length_summary).

## `top_ngrams`

**What it is**

Counts the n-grams of each text column, single words by default or runs of `n` words in a row, after removing stop words: very common words such as "the" and "is". It lists the most frequent, with how often each is written and the percent of rows that hold it. It answers "what does this text say most often?"

**What to look for**

- `pct_rows`: how many rows say it. In the demo data `customer` is in 94% of notes, a template word ("Customer said ...") that says nothing.
- Pairs (`n=2`) when single words are vague: `setting autopay` says more than `setting`.
- The same call on each class of the target, as the demo notebook does: `outage`, `cancel` and `price` rank high among churned customers only. Follow up with `nmf_topics`.

**Traps**

- A count favours n-grams found everywhere. Read counts for what is said most; read `top_tfidf` for what sets some rows apart.
- Stop words are never shown. scikit-learn's list holds `none`, so the demo sentinel is hidden here; `text_length_summary` finds it.
- Spellings are not joined: `cancel` and `cancelled` are two n-grams.
- The polars version counts a sample of large data; see the catalogue.

**Read more**

- [Wikipedia: N-gram](https://en.wikipedia.org/wiki/N-gram)
- [Wikipedia: Stop word](https://en.wikipedia.org/wiki/Stop_word)
- [scikit-learn: `CountVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)
- [scikit-learn: Using stop words](https://scikit-learn.org/stable/modules/feature_extraction.html#using-stop-words), on the known issues of the `"english"` list.

What it shows and returns: [`top_ngrams` in the function catalogue](../functions/text.md#top_ngrams).

## `top_tfidf`

**What it is**

Ranks the n-grams of each text column by their mean TF-IDF weight (term frequency–inverse document frequency). A count says only how often an n-gram is written; a TF-IDF weight is high where the n-gram is frequent in a row but found in few rows, and low where it is in nearly every row. It answers "which n-grams mark out some rows from the rest?"

**What to look for**

- How the ranking differs from `top_ngrams`. Read the counts for what is said most often; read TF-IDF for what sets rows apart, such as the subject of a note.
- An n-gram that ranks higher here than by count: rarer, but it stands out in the rows that hold it. `nmf_topics` shows what it goes with.
- Pairs (`n=2`), as in `top_ngrams`.

**Traps**

- The weight is a mean over all the column's non-missing rows, so an n-gram in many rows can still rank first. In the demo data `customer`, in 94% of notes, still does, though less far ahead: 0.21 against `asked`'s 0.12, where the counts were 5,037 against 1,452.
- Stop words and spellings as in `top_ngrams`.
- The polars version works from a sample of large data; see the catalogue.

**Read more**

- [Wikipedia: tf–idf](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [scikit-learn: Tf–idf term weighting](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [scikit-learn: `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

What it shows and returns: [`top_tfidf` in the function catalogue](../functions/text.md#top_tfidf).

## `nmf_topics`

**What it is**

Finds topics: groups of n-grams that tend to appear together in the same rows. NMF (non-negative matrix factorization) explains each row's TF-IDF weights as a mix of a few topics, each a set of n-gram weights, none below zero, so a topic reads as a list of n-grams. It answers "what are this column's rows about?"

**What to look for**

- Each topic's n-grams. A topic has no name: you name it from them. One demo topic reads `lost, service, outage`: outages.
- `pct_rows`: the share of rows a topic is the strongest in. Topics are numbered, not ranked.
- `n_rows` adding up to fewer than the non-missing rows: the rest belong to no topic, such as the demo data's 195 `none` notes (a stop word).
- A topic that may explain the target, such as outages: compare `top_ngrams` across its classes.

**Traps**

- The topics change with `n_topics`. With 5, the demo data has no topic for outages, price or cancelling; with 10, each has one.
- A topic with few rows may be noise, not a real subject.
- Each row counts for its strongest topic only, though it may mix several.
- Other data gives other topics: a filtered set, or the polars version's sample of large data (see the catalogue).

**Read more**

- [Wikipedia: Non-negative matrix factorization](https://en.wikipedia.org/wiki/Non-negative_matrix_factorization)
- [Wikipedia: Topic model](https://en.wikipedia.org/wiki/Topic_model)
- [scikit-learn: `NMF`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html)
- [scikit-learn: Topic extraction with NMF and LDA](https://scikit-learn.org/stable/auto_examples/applications/plot_topics_extraction_with_nmf_lda.html)

What it shows and returns: [`nmf_topics` in the function catalogue](../functions/text.md#nmf_topics).
