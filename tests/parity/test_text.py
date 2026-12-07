"""Parity tests for the text functions.

The same data fed to both packages gives the same table. Floats are
compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda


# --- text_length_summary -----------------------------------------------------


def test_text_length_summary_parity_on_notes(notes_pd, notes_pl):
    expected = pandas_eda.text_length_summary(notes_pd, ["note", "tag", "reply"])

    summary = polars_eda.text_length_summary(notes_pl, ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, expected)


def test_text_length_summary_parity_with_no_rows(notes_pd, notes_pl):
    expected = pandas_eda.text_length_summary(notes_pd.head(0), ["note", "tag", "reply"])

    summary = polars_eda.text_length_summary(notes_pl.head(0), ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, expected)


def test_text_length_summary_parity_on_the_demo_data(churn_pd, churn_pl):
    # The demo notebooks' text column, read from the CSV: missing values and a "none" sentinel.
    expected = pandas_eda.text_length_summary(churn_pd, ["support_note"])

    summary = polars_eda.text_length_summary(churn_pl, ["support_note"])

    pd.testing.assert_frame_equal(summary, expected)


# --- top_ngrams --------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [{}, {"n": 2}, {"stop_words": None}, {"stop_words": ["slow", "the"]}, {"top_n": 2}],
)
def test_top_ngrams_parity_on_reviews(reviews_pd, reviews_pl, arguments):
    columns = ["review", "tag", "reply", "topic"]
    expected = pandas_eda.top_ngrams(reviews_pd, columns, **arguments)

    table = polars_eda.top_ngrams(reviews_pl, columns, **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_top_ngrams_parity_with_no_rows(reviews_pd, reviews_pl):
    expected = pandas_eda.top_ngrams(reviews_pd.head(0), ["review"])

    table = polars_eda.top_ngrams(reviews_pl.head(0), ["review"])

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("n", [1, 2])
def test_top_ngrams_parity_on_the_demo_data_prints_nothing_about_sampling(churn_pd, churn_pl, n, capsys):
    # 5,000 rows, under max_rows: polars uses every row, as pandas does.
    expected = pandas_eda.top_ngrams(churn_pd, ["support_note"], n=n)

    table = polars_eda.top_ngrams(churn_pl, ["support_note"], n=n)

    pd.testing.assert_frame_equal(table, expected)
    assert "sample" not in capsys.readouterr().out


# --- top_tfidf ---------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [{}, {"n": 2}, {"stop_words": None}, {"stop_words": ["slow", "the"]}, {"top_n": 2}],
)
def test_top_tfidf_parity_on_reviews(reviews_pd, reviews_pl, arguments):
    columns = ["review", "tag", "reply", "topic"]
    expected = pandas_eda.top_tfidf(reviews_pd, columns, **arguments)

    table = polars_eda.top_tfidf(reviews_pl, columns, **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_top_tfidf_parity_with_no_rows(reviews_pd, reviews_pl):
    expected = pandas_eda.top_tfidf(reviews_pd.head(0), ["review"])

    table = polars_eda.top_tfidf(reviews_pl.head(0), ["review"])

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("n", [1, 2])
def test_top_tfidf_parity_on_the_demo_data_prints_nothing_about_sampling(churn_pd, churn_pl, n, capsys):
    # 5,000 rows, under max_rows: polars uses every row, as pandas does.
    expected = pandas_eda.top_tfidf(churn_pd, ["support_note"], n=n)

    table = polars_eda.top_tfidf(churn_pl, ["support_note"], n=n)

    pd.testing.assert_frame_equal(table, expected)
    assert "sample" not in capsys.readouterr().out


# --- nmf_topics --------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"n_topics": 2},
        {"n_topics": 3},
        {"n_topics": 2, "n": 2},
        {"n_topics": 2, "top_n": 1},
        {"n_topics": 2, "stop_words": None},
    ],
)
def test_nmf_topics_parity_on_topics(topics_pd, topics_pl, arguments):
    expected = pandas_eda.nmf_topics(topics_pd, ["note"], **arguments)

    table = polars_eda.nmf_topics(topics_pl, ["note"], **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_nmf_topics_parity_at_max_rows(notes_100_pd, notes_100_pl):
    expected = pandas_eda.nmf_topics(notes_100_pd, ["note"], n_topics=5)

    table = polars_eda.nmf_topics(notes_100_pl, ["note"], n_topics=5, max_rows=100)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("n", [1, 2])
def test_nmf_topics_parity_on_the_demo_data_prints_nothing_about_sampling(churn_pd, churn_pl, n, capsys):
    # 5,000 rows, under max_rows: polars uses every row, as pandas does.
    expected = pandas_eda.nmf_topics(churn_pd, ["support_note"], n=n)

    table = polars_eda.nmf_topics(churn_pl, ["support_note"], n=n)

    pd.testing.assert_frame_equal(table, expected)
    assert "sample" not in capsys.readouterr().out
