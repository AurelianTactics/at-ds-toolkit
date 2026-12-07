"""Text column summaries of a polars DataFrame, returned as pandas DataFrames.

A text column is one the caller names: every function here takes the names
in ``columns`` and checks them with _check_text_columns.

These functions show words from the raw text, so PII written inside a text
column (a name or an email in a note) will be shown. ``screen_pii`` masks
or clears whole values only; it does not look inside them.
"""

import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from ._helpers import _check_columns_exist, _display_form, _n_missing, _sample_rows


def text_length_summary(df: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Display and return how long each text column's values are, in characters and in words.

    ``columns`` names the text columns. Each must hold strings; a column
    that is not in df, or holds anything else, raises a ValueError naming it.

    Warning: text functions show words from the raw text, so PII written
    inside a text column will be shown. ``screen_pii`` masks whole values
    only.

    One row per text column, in the order given, indexed by column name.
    Missing values are ignored:

    - ``n``: the number of non-missing values
    - ``n_unique``: the number of distinct non-missing values
    - ``chars_min``, ``chars_median``, ``chars_mean``, ``chars_max``: the
      number of characters in each value
    - ``words_min``, ``words_median``, ``words_mean``, ``words_max``: the
      number of words in each value. Words are the pieces between spaces
      (or tabs or line breaks), so several spaces in a row, or spaces at
      the ends, add no words; the empty string has 0 words.

    A text column with no values (all missing, or no rows) has ``n`` 0 and
    missing statistics.

    Plain polars on all rows. Displays the table with its index as columns
    (a ``column`` column), rounded to 3 decimals; returns it as a pandas
    DataFrame, indexed, at full precision.
    """
    _check_text_columns(df, columns)
    rows = {}
    for name in columns:
        values = df[name].drop_nulls()
        if values.dtype != pl.String:
            # A column that passed the check but is not a String column has no values.
            values = pl.Series(name, [], dtype=pl.String)
        chars = values.str.len_chars()
        words = values.str.count_matches(r"\S+")
        rows[name] = [
            values.len(),
            values.n_unique(),
            chars.min(),
            chars.median(),
            chars.mean(),
            chars.max(),
            words.min(),
            words.median(),
            words.mean(),
            words.max(),
        ]
    statistics = [
        "chars_min",
        "chars_median",
        "chars_mean",
        "chars_max",
        "words_min",
        "words_median",
        "words_mean",
        "words_max",
    ]
    summary = pd.DataFrame.from_dict(rows, orient="index", columns=["n", "n_unique"] + statistics)
    summary = summary.astype({"n": "int64", "n_unique": "int64", **{name: "float64" for name in statistics}})
    display(_display_form(summary))
    return summary


def top_ngrams(
    df: pl.DataFrame,
    columns: list[str],
    n: int = 1,
    top_n: int = 20,
    stop_words: str | list[str] | None = "english",
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """Display and return the most frequent n-grams of each text column.

    ``columns`` names the text columns. Each must hold strings; a column
    that is not in df, or holds anything else, raises a ValueError naming it.

    Warning: text functions show words from the raw text, so PII written
    inside a text column will be shown. ``screen_pii`` masks whole values
    only.

    Words are split by scikit-learn's default rule: lowercased, runs of two
    or more letters or digits. Stop words are removed, then the n-grams of
    exactly ``n`` words are formed. ``stop_words`` is ``"english"``
    (scikit-learn's list), ``None`` (keep every word) or a list of words.
    Missing values are ignored.

    One long table with a plain 0..n index:

    - ``column``: the text column
    - ``ngram``: the n-gram, its words joined by spaces
    - ``n``: the number of times it appears, counting each time in a row
    - ``pct_rows``: the percent of the column's non-missing rows that
      contain it

    Per text column, in the order given, its ``top_n`` n-grams by ``n``,
    most first; ties go to the n-gram that sorts first as text. A text
    column with no words left (all missing, or only stop words) adds no rows.

    When ``df`` has more than ``max_rows`` rows, the n-grams are counted in
    a seeded random sample of ``max_rows`` rows (the same sample on every
    run), and "(sample of N of M rows)" is printed first. With ``max_rows``
    rows or fewer, every row is used.

    Displays the table rounded to 3 decimals; returns it as a pandas
    DataFrame, at full precision.
    """
    _check_text_columns(df, columns)
    sample = _sample_text_rows(df, columns, max_rows)
    tables = []
    for name in columns:
        values = _text_values(sample[name])
        if not _has_ngrams(values, n, stop_words):
            continue
        vectorizer = CountVectorizer(**_ngram_settings(n, stop_words))
        counts = vectorizer.fit_transform(values)
        table = pd.DataFrame(
            {
                "column": name,
                "ngram": vectorizer.get_feature_names_out(),
                "n": np.asarray(counts.sum(axis=0)).ravel(),
                "pct_rows": 100 * np.asarray((counts > 0).sum(axis=0)).ravel() / len(values),
            }
        )
        tables.append(table.sort_values(["n", "ngram"], ascending=[False, True]).head(top_n))
    table = _long_table(tables, {"column": "object", "ngram": "object", "n": "int64", "pct_rows": "float64"})
    display(_display_form(table))
    return table


def top_tfidf(
    df: pl.DataFrame,
    columns: list[str],
    n: int = 1,
    top_n: int = 20,
    stop_words: str | list[str] | None = "english",
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """Display and return the n-grams of each text column with the highest mean TF-IDF weight.

    An n-gram found in only some rows, but often in them, ranks above one
    found in nearly every row, which ``top_ngrams`` would put first.

    ``columns`` names the text columns. Each must hold strings; a column
    that is not in df, or holds anything else, raises a ValueError naming it.

    Warning: text functions show words from the raw text, so PII written
    inside a text column will be shown. ``screen_pii`` masks whole values
    only.

    N-grams are formed as in ``top_ngrams``: words split by scikit-learn's
    default rule (lowercased, runs of two or more letters or digits), stop
    words removed, then n-grams of exactly ``n`` words. ``stop_words`` is
    ``"english"`` (scikit-learn's list), ``None`` or a list of words.
    Missing values are ignored.

    One long table with a plain 0..n index:

    - ``column``: the text column
    - ``ngram``: the n-gram, its words joined by spaces
    - ``tfidf_mean``: the mean over the column's non-missing rows of
      scikit-learn's default TF-IDF weight (``TfidfVectorizer``): the
      n-gram's count in the row times
      (ln((1 + rows) / (1 + rows with the n-gram)) + 1); then each row's
      weights are scaled to a length of 1 (divided by the square root of
      their sum of squares). A row without the n-gram counts as 0.

    Per text column, in the order given, its ``top_n`` n-grams by
    ``tfidf_mean``, highest first; ties go to the n-gram that sorts first as
    text. A text column with no words left (all missing, or only stop words)
    adds no rows.

    When ``df`` has more than ``max_rows`` rows, the weights come from a
    seeded random sample of ``max_rows`` rows (the same sample on every
    run), and "(sample of N of M rows)" is printed first. With ``max_rows``
    rows or fewer, every row is used.

    Displays the table rounded to 3 decimals; returns it as a pandas
    DataFrame, at full precision.
    """
    _check_text_columns(df, columns)
    sample = _sample_text_rows(df, columns, max_rows)
    tables = []
    for name in columns:
        values = _text_values(sample[name])
        if not _has_ngrams(values, n, stop_words):
            continue
        vectorizer = TfidfVectorizer(**_ngram_settings(n, stop_words))
        weights = vectorizer.fit_transform(values)
        table = pd.DataFrame(
            {
                "column": name,
                "ngram": vectorizer.get_feature_names_out(),
                "tfidf_mean": np.asarray(weights.mean(axis=0)).ravel(),
            }
        )
        tables.append(table.sort_values(["tfidf_mean", "ngram"], ascending=[False, True]).head(top_n))
    table = _long_table(tables, {"column": "object", "ngram": "object", "tfidf_mean": "float64"})
    display(_display_form(table))
    return table


_TOPIC_DTYPES = {"column": "object", "topic": "int64", "ngrams": "object", "n_rows": "int64", "pct_rows": "float64"}


def nmf_topics(
    df: pl.DataFrame,
    columns: list[str],
    n_topics: int = 10,
    top_n: int = 10,
    n: int = 1,
    stop_words: str | list[str] | None = "english",
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """Display and return the topics of each text column, found by scikit-learn's NMF on TF-IDF weights.

    ``columns`` names the text columns. Each must hold strings; a column
    that is not in df, or holds anything else, raises a ValueError naming it.

    Warning: text functions show words from the raw text, so PII written
    inside a text column will be shown. ``screen_pii`` masks whole values
    only.

    N-grams are formed as in ``top_ngrams``: words split by scikit-learn's
    default rule (lowercased, runs of two or more letters or digits), stop
    words removed, then n-grams of exactly ``n`` words. ``stop_words`` is
    ``"english"`` (scikit-learn's list), ``None`` or a list of words.
    Missing values are ignored. N-grams found in fewer than 2 rows, or in
    more than 95% of rows, are left out.

    Per text column, its non-missing rows get scikit-learn's default TF-IDF
    weights, and NMF splits them into ``n_topics`` topics. NMF starts from
    the same point (an SVD of the weights, not a random one) and has a fixed
    seed, so the same data always gives the same topics. A text column with
    fewer than ``n_topics`` non-missing rows, or fewer than ``n_topics``
    n-grams once those are left out, raises a ValueError naming it.

    One long table with a plain 0..n index, per text column in the order
    given, one row per topic:

    - ``column``: the text column
    - ``topic``: the topic's number, 1 to ``n_topics``
    - ``ngrams``: the topic's ``top_n`` strongest n-grams, strongest first,
      joined by ", " (ties go to the n-gram that sorts first as text). An
      n-gram with no weight in the topic is not listed.
    - ``n_rows``: the number of non-missing rows whose strongest topic it is
    - ``pct_rows``: ``n_rows`` as a percent of the column's non-missing rows

    A row with no weight on any topic (no n-gram kept) belongs to none, so
    ``n_rows`` may add up to fewer than the non-missing rows. Only the
    topics are returned, not each row's topic.

    When ``df`` has more than ``max_rows`` rows, the topics come from a
    seeded random sample of ``max_rows`` rows (the same sample on every
    run), and "(sample of N of M rows)" is printed first. With ``max_rows``
    rows or fewer, every row is used.

    Displays the table rounded to 3 decimals; returns it as a pandas
    DataFrame, at full precision.
    """
    _check_text_columns(df, columns)
    sample = _sample_text_rows(df, columns, max_rows)
    tables = []
    for name in columns:
        values = _text_values(sample[name])
        tables.append(_column_topics(name, values, n_topics, top_n, n, stop_words))
    table = _long_table(tables, _TOPIC_DTYPES)
    display(_display_form(table))
    return table


def _column_topics(
    name: str, values: list[str], n_topics: int, top_n: int, n: int, stop_words: str | list[str] | None
) -> pd.DataFrame:
    """Return nmf_topics' table for one text column, named name, from its non-missing values.

    Raises a ValueError naming the column when it has fewer than n_topics
    values, or fewer than n_topics n-grams in 2 rows or more and in 95% of
    rows or fewer.
    """
    n_ngrams = _n_topic_ngrams(values, n, stop_words)
    if len(values) < n_topics or n_ngrams < n_topics:
        raise ValueError(
            f"Column {name!r} has too few rows or n-grams for {n_topics} topics: "
            f"{len(values)} non-missing rows and {n_ngrams} n-grams in 2 rows or more and in 95% of rows or fewer."
        )
    vectorizer = TfidfVectorizer(**_ngram_settings(n, stop_words), min_df=2, max_df=0.95)
    weights = vectorizer.fit_transform(values)
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=0)
    row_topics = nmf.fit_transform(weights)
    # Each row's strongest topic, numbered from 1; a row with no weight on any topic gets none (0).
    strongest = np.where(row_topics.max(axis=1) > 0, row_topics.argmax(axis=1) + 1, 0)
    topics = range(1, n_topics + 1)
    n_rows = [int((strongest == topic).sum()) for topic in topics]
    ngrams = vectorizer.get_feature_names_out()
    return pd.DataFrame(
        {
            "column": name,
            "topic": list(topics),
            "ngrams": [_strongest_ngrams(ngrams, topic_weights, top_n) for topic_weights in nmf.components_],
            "n_rows": n_rows,
            "pct_rows": [100 * count / len(values) for count in n_rows],
        }
    )


def _n_topic_ngrams(values: list[str], n: int, stop_words: str | list[str] | None) -> int:
    """Count the n-grams of values that nmf_topics keeps: those in 2 rows or more and in 95% of rows or fewer."""
    if not _has_ngrams(values, n, stop_words):
        return 0
    counts = CountVectorizer(**_ngram_settings(n, stop_words)).fit_transform(values)
    rows_with = np.asarray((counts > 0).sum(axis=0)).ravel()
    return int(((rows_with >= 2) & (rows_with <= 0.95 * len(values))).sum())


def _strongest_ngrams(ngrams: np.ndarray, weights: np.ndarray, top_n: int) -> str:
    """Join by ", " the top_n n-grams with the most weight, strongest first, leaving out those with none.

    Ties go to the n-gram that sorts first as text.
    """
    table = pd.DataFrame({"ngram": ngrams, "weight": weights})
    table = table[table["weight"] > 0].sort_values(["weight", "ngram"], ascending=[False, True])
    return ", ".join(table["ngram"].head(top_n))


def _sample_text_rows(df: pl.DataFrame, columns: list[str], max_rows: int) -> pl.DataFrame:
    """Return df's columns, cut to a seeded random sample of max_rows rows when df has more.

    When a sample is taken, prints "(sample of N of M rows)", so the owner
    knows the result is not from all rows. The text functions sample before
    passing a column to scikit-learn, which holds every value as a Python
    string.
    """
    sample = _sample_rows(df.select(columns), max_rows)
    if sample.height < df.height:
        print(f"(sample of {sample.height:,} of {df.height:,} rows)")
    return sample


def _text_values(column: pl.Series) -> list[str]:
    """Return a text column's non-missing values as a list of strings, ready for scikit-learn.

    A column that is not a String column has passed _check_text_columns only
    because it has no values, so it gives none.
    """
    if column.dtype != pl.String:
        return []
    return column.drop_nulls().to_list()


def _ngram_settings(n: int, stop_words: str | list[str] | None) -> dict:
    """Return the settings every text function gives a scikit-learn vectorizer, to form its n-grams.

    Words are split by scikit-learn's default rule: lowercased, runs of two
    or more letters or digits. ``stop_words`` (``"english"``, ``None`` or a
    list of words) are removed, then the n-grams of exactly ``n`` words are
    formed.
    """
    return {"lowercase": True, "token_pattern": r"(?u)\b\w\w+\b", "stop_words": stop_words, "ngram_range": (n, n)}


def _has_ngrams(values: list[str], n: int, stop_words: str | list[str] | None) -> bool:
    """True when at least one of values has an n-gram, as _ngram_settings forms them.

    A scikit-learn vectorizer raises an error on values with no n-grams at
    all (none, or only stop words), so the text functions check first.
    """
    find_ngrams = CountVectorizer(**_ngram_settings(n, stop_words)).build_analyzer()
    return any(find_ngrams(value) for value in values)


def _long_table(tables: list[pd.DataFrame], dtypes: dict[str, str]) -> pd.DataFrame:
    """Stack the per-column tables into one long table with a plain 0..n index and the given dtypes.

    With no tables, returns an empty table that still has its columns.
    """
    if not tables:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()})
    return pd.concat(tables, ignore_index=True).astype(dtypes)


def _check_text_columns(df: pl.DataFrame, columns: list[str]) -> None:
    """Raise a ValueError naming the first of columns that is not in df or does not hold strings.

    Every text function calls this on its ``columns``. A column holds
    strings when it is a String column. A column with no values (all
    missing, or no rows) passes, whatever its dtype, as in pandas.
    """
    _check_columns_exist(df, columns)
    for name in columns:
        column = df[name]
        if column.dtype != pl.String and _n_missing(column) < column.len():
            raise ValueError(f"Column {name!r} is not a text column: it does not hold strings.")
