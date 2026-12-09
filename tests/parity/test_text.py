"""Parity tests for the text functions.

The same data fed to both packages gives the same table. Floats are
compared with pandas' default tolerance.
"""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.text import NOTES, REVIEWS, TOPICS, many_notes

# --- text_length_summary -----------------------------------------------------


def test_text_length_summary_parity_on_notes():
    expected = pandas_eda.text_length_summary(frame(NOTES, "pandas"), ["note", "tag", "reply"])

    summary = polars_eda.text_length_summary(frame(NOTES, "polars"), ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, expected)


def test_text_length_summary_parity_with_no_rows():
    expected = pandas_eda.text_length_summary(frame(NOTES, "pandas").head(0), ["note", "tag", "reply"])

    summary = polars_eda.text_length_summary(frame(NOTES, "polars").head(0), ["note", "tag", "reply"])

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
def test_top_ngrams_parity_on_reviews(arguments):
    columns = ["review", "tag", "reply", "topic"]
    expected = pandas_eda.top_ngrams(frame(REVIEWS, "pandas"), columns, **arguments)

    table = polars_eda.top_ngrams(frame(REVIEWS, "polars"), columns, **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_top_ngrams_parity_with_no_rows():
    expected = pandas_eda.top_ngrams(frame(REVIEWS, "pandas").head(0), ["review"])

    table = polars_eda.top_ngrams(frame(REVIEWS, "polars").head(0), ["review"])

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
def test_top_tfidf_parity_on_reviews(arguments):
    columns = ["review", "tag", "reply", "topic"]
    expected = pandas_eda.top_tfidf(frame(REVIEWS, "pandas"), columns, **arguments)

    table = polars_eda.top_tfidf(frame(REVIEWS, "polars"), columns, **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_top_tfidf_parity_with_no_rows():
    expected = pandas_eda.top_tfidf(frame(REVIEWS, "pandas").head(0), ["review"])

    table = polars_eda.top_tfidf(frame(REVIEWS, "polars").head(0), ["review"])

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
def test_nmf_topics_parity_on_topics(arguments):
    expected = pandas_eda.nmf_topics(frame(TOPICS, "pandas"), ["note"], **arguments)

    table = polars_eda.nmf_topics(frame(TOPICS, "polars"), ["note"], **arguments)

    pd.testing.assert_frame_equal(table, expected)


def test_nmf_topics_parity_at_max_rows():
    expected = pandas_eda.nmf_topics(frame(many_notes(100), "pandas"), ["note"], n_topics=5)

    table = polars_eda.nmf_topics(frame(many_notes(100), "polars"), ["note"], n_topics=5, max_rows=100)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("n", [1, 2])
def test_nmf_topics_parity_on_the_demo_data_prints_nothing_about_sampling(churn_pd, churn_pl, n, capsys):
    # 5,000 rows, under max_rows: polars uses every row, as pandas does.
    expected = pandas_eda.nmf_topics(churn_pd, ["support_note"], n=n)

    table = polars_eda.nmf_topics(churn_pl, ["support_note"], n=n)

    pd.testing.assert_frame_equal(table, expected)
    assert "sample" not in capsys.readouterr().out


# --- a column named twice ----------------------------------------------------


@pytest.mark.parametrize(
    ("function", "data", "columns", "arguments"),
    [
        pytest.param("top_ngrams", REVIEWS, ["review", "tag"], {}, id="top_ngrams"),
        pytest.param("top_tfidf", REVIEWS, ["review", "tag"], {}, id="top_tfidf"),
        pytest.param("nmf_topics", TOPICS, ["note"], {"n_topics": 2}, id="nmf_topics"),
    ],
)
def test_text_functions_parity_on_a_column_named_twice_summarise_it_once(function, data, columns, arguments):
    expected = getattr(pandas_eda, function)(frame(data, "pandas"), columns, **arguments)
    twice = columns + [columns[0]]

    pandas_table = getattr(pandas_eda, function)(frame(data, "pandas"), twice, **arguments)
    polars_table = getattr(polars_eda, function)(frame(data, "polars"), twice, **arguments)

    pd.testing.assert_frame_equal(pandas_table, expected)
    pd.testing.assert_frame_equal(polars_table, expected)
