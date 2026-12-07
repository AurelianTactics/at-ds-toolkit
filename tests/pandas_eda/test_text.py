"""Tests for text_length_summary in pandas_eda."""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda
from data.text import (
    COLOURS,
    PETS,
    REVIEWS,
    THIRDS,
    colours_tfidf,
    ngram_table,
    pets_tfidf,
    pets_tfidf_display,
    review_pairs,
    review_words,
    review_words_with_stop_words,
    review_words_without_slow_and_the,
    reviews_words_top_2,
    tfidf_table,
    thirds_words_display,
)


# --- text_length_summary -----------------------------------------------------


def test_text_length_summary_counts_characters_and_words_by_hand(notes_pd, notes_lengths):
    summary = pandas_eda.text_length_summary(notes_pd, ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, notes_lengths)


def test_text_length_summary_with_no_rows_has_a_row_per_column_with_n_0(notes_pd, length_table):
    summary = pandas_eda.text_length_summary(notes_pd.head(0), ["note", "tag"])

    nothing = [0, 0] + [float("nan")] * 8
    pd.testing.assert_frame_equal(summary, length_table({"note": nothing, "tag": nothing}))


def test_text_length_summary_all_missing_float_column_has_n_0(length_table):
    # pandas reads a CSV column with no values as floats, all NaN.
    df = pd.DataFrame({"note": [float("nan")] * 3})

    summary = pandas_eda.text_length_summary(df, ["note"])

    pd.testing.assert_frame_equal(summary, length_table({"note": [0, 0] + [float("nan")] * 8}))


def test_text_length_summary_unknown_column_raises(notes_pd):
    with pytest.raises(ValueError, match="'nots'"):
        pandas_eda.text_length_summary(notes_pd, ["note", "nots"])


def test_text_length_summary_column_that_does_not_hold_strings_raises(notes_pd):
    with pytest.raises(ValueError, match="'score' is not a text column"):
        pandas_eda.text_length_summary(notes_pd, ["note", "score"])


def test_text_length_summary_column_of_strings_and_other_values_raises():
    df = pd.DataFrame({"note": ["late", 3, None]})

    with pytest.raises(ValueError, match="'note' is not a text column"):
        pandas_eda.text_length_summary(df, ["note"])


def test_text_length_summary_column_of_categories_raises():
    df = pd.DataFrame({"note": pd.Categorical(["late", "lost"])})

    with pytest.raises(ValueError, match="'note' is not a text column"):
        pandas_eda.text_length_summary(df, ["note"])


def test_text_length_summary_displays_column_names_as_a_column_rounded_to_3_decimals(
    notes_pd, notes_lengths_display, every_column_printed, capsys
):
    pandas_eda.text_length_summary(notes_pd, ["note", "tag", "reply"])

    out = capsys.readouterr().out
    assert out.strip() == notes_lengths_display.to_string().strip()


# --- top_ngrams --------------------------------------------------------------


def test_top_ngrams_counts_words_and_rows_by_hand():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review"])

    pd.testing.assert_frame_equal(table, review_words())


def test_top_ngrams_counts_pairs_of_words_formed_after_stop_words_go():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review"], n=2)

    pd.testing.assert_frame_equal(table, review_pairs())


def test_top_ngrams_with_no_stop_words_keeps_every_word():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review"], stop_words=None)

    pd.testing.assert_frame_equal(table, review_words_with_stop_words())


def test_top_ngrams_with_a_list_of_stop_words_removes_only_those():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review"], stop_words=["slow", "the"])

    pd.testing.assert_frame_equal(table, review_words_without_slow_and_the())


def test_top_ngrams_puts_several_columns_in_one_table_and_skips_columns_with_no_words():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review", "tag", "reply", "topic"], top_n=2)

    pd.testing.assert_frame_equal(table, reviews_words_top_2())


def test_top_ngrams_with_no_words_left_returns_an_empty_table_with_its_columns():
    table = pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["tag", "reply"])

    pd.testing.assert_frame_equal(table, ngram_table([]))


def test_top_ngrams_all_missing_float_column_adds_no_rows():
    # pandas reads a CSV column with no values as floats, all NaN.
    df = pd.DataFrame({"note": [float("nan")] * 3})

    table = pandas_eda.top_ngrams(df, ["note"])

    pd.testing.assert_frame_equal(table, ngram_table([]))


def test_top_ngrams_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review", "nots"])


def test_top_ngrams_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        pandas_eda.top_ngrams(pd.DataFrame(REVIEWS), ["review", "score"])


def test_top_ngrams_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    pandas_eda.top_ngrams(pd.DataFrame(THIRDS), ["note"])

    out = capsys.readouterr().out
    assert out.strip() == thirds_words_display().to_string().strip()


# --- top_tfidf ---------------------------------------------------------------


def test_top_tfidf_gives_the_mean_weight_over_non_missing_rows_by_hand():
    table = pandas_eda.top_tfidf(pd.DataFrame(COLOURS), ["note"])

    pd.testing.assert_frame_equal(table, colours_tfidf())


def test_top_tfidf_ties_go_to_the_ngram_that_sorts_first():
    table = pandas_eda.top_tfidf(pd.DataFrame(PETS), ["note"])

    pd.testing.assert_frame_equal(table, pets_tfidf())


def test_top_tfidf_keeps_the_top_n_of_each_column():
    table = pandas_eda.top_tfidf(pd.DataFrame(COLOURS), ["note"], top_n=1)

    pd.testing.assert_frame_equal(table, colours_tfidf().head(1))


def test_top_tfidf_with_no_words_left_returns_an_empty_table_with_its_columns():
    table = pandas_eda.top_tfidf(pd.DataFrame(REVIEWS), ["tag", "reply"])

    pd.testing.assert_frame_equal(table, tfidf_table([]))


def test_top_tfidf_puts_several_columns_in_one_table():
    table = pandas_eda.top_tfidf(pd.DataFrame(REVIEWS), ["tag", "topic"], stop_words=None)

    assert table["column"].tolist() == ["tag", "tag", "topic", "topic"]
    assert table["ngram"].tolist() == ["and", "the", "price", "outage"]


def test_top_tfidf_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        pandas_eda.top_tfidf(pd.DataFrame(REVIEWS), ["review", "nots"])


def test_top_tfidf_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        pandas_eda.top_tfidf(pd.DataFrame(REVIEWS), ["review", "score"])


def test_top_tfidf_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    pandas_eda.top_tfidf(pd.DataFrame(PETS), ["note"])

    out = capsys.readouterr().out
    assert out.strip() == pets_tfidf_display().to_string().strip()
