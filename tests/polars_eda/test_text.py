"""Tests for text_length_summary in polars_eda."""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda
from data.text import (
    COLOURS,
    PETS,
    REVIEWS,
    THIRDS,
    colours_tfidf,
    many_notes,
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


def test_text_length_summary_counts_characters_and_words_by_hand(notes_pl, notes_lengths):
    summary = polars_eda.text_length_summary(notes_pl, ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, notes_lengths)


def test_text_length_summary_with_no_rows_has_a_row_per_column_with_n_0(notes_pl, length_table):
    summary = polars_eda.text_length_summary(notes_pl.head(0), ["note", "tag"])

    nothing = [0, 0] + [float("nan")] * 8
    pd.testing.assert_frame_equal(summary, length_table({"note": nothing, "tag": nothing}))


def test_text_length_summary_all_missing_float_column_has_n_0(length_table):
    df = pl.DataFrame({"note": [float("nan"), None, float("nan")]})

    summary = polars_eda.text_length_summary(df, ["note"])

    pd.testing.assert_frame_equal(summary, length_table({"note": [0, 0] + [float("nan")] * 8}))


def test_text_length_summary_unknown_column_raises(notes_pl):
    with pytest.raises(ValueError, match="'nots'"):
        polars_eda.text_length_summary(notes_pl, ["note", "nots"])


def test_text_length_summary_column_that_does_not_hold_strings_raises(notes_pl):
    with pytest.raises(ValueError, match="'score' is not a text column"):
        polars_eda.text_length_summary(notes_pl, ["note", "score"])


def test_text_length_summary_column_of_categories_raises():
    df = pl.DataFrame({"note": pl.Series(["late", "lost"], dtype=pl.Categorical)})

    with pytest.raises(ValueError, match="'note' is not a text column"):
        polars_eda.text_length_summary(df, ["note"])


def test_text_length_summary_displays_column_names_as_a_column_rounded_to_3_decimals(
    notes_pl, notes_lengths_display, every_column_printed, capsys
):
    polars_eda.text_length_summary(notes_pl, ["note", "tag", "reply"])

    out = capsys.readouterr().out
    assert out.strip() == notes_lengths_display.to_string().strip()


# --- top_ngrams --------------------------------------------------------------


def test_top_ngrams_counts_words_and_rows_by_hand():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review"])

    pd.testing.assert_frame_equal(table, review_words())


def test_top_ngrams_counts_pairs_of_words_formed_after_stop_words_go():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review"], n=2)

    pd.testing.assert_frame_equal(table, review_pairs())


def test_top_ngrams_with_no_stop_words_keeps_every_word():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review"], stop_words=None)

    pd.testing.assert_frame_equal(table, review_words_with_stop_words())


def test_top_ngrams_with_a_list_of_stop_words_removes_only_those():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review"], stop_words=["slow", "the"])

    pd.testing.assert_frame_equal(table, review_words_without_slow_and_the())


def test_top_ngrams_puts_several_columns_in_one_table_and_skips_columns_with_no_words():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review", "tag", "reply", "topic"], top_n=2)

    pd.testing.assert_frame_equal(table, reviews_words_top_2())


def test_top_ngrams_with_no_words_left_returns_an_empty_table_with_its_columns():
    table = polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["tag", "reply"])

    pd.testing.assert_frame_equal(table, ngram_table([]))


def test_top_ngrams_all_missing_float_column_adds_no_rows():
    df = pl.DataFrame({"note": [float("nan"), None, float("nan")]})

    table = polars_eda.top_ngrams(df, ["note"])

    pd.testing.assert_frame_equal(table, ngram_table([]))


def test_top_ngrams_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review", "nots"])


def test_top_ngrams_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        polars_eda.top_ngrams(pl.DataFrame(REVIEWS), ["review", "score"])


def test_top_ngrams_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    polars_eda.top_ngrams(pl.DataFrame(THIRDS), ["note"])

    out = capsys.readouterr().out
    assert out.strip() == thirds_words_display().to_string().strip()


def test_top_ngrams_samples_a_frame_larger_than_max_rows(capsys):
    polars_eda.top_ngrams(pl.DataFrame(many_notes(1_000)), ["note"], max_rows=100)

    out = capsys.readouterr().out
    assert out.splitlines()[0] == "(sample of 100 of 1,000 rows)"


def test_top_ngrams_counts_only_the_sampled_rows():
    table = polars_eda.top_ngrams(pl.DataFrame(many_notes(1_000)), ["note"], top_n=100, max_rows=100)

    # Each row has one "word..." and one "other...": 100 sampled rows, 200 n-grams.
    assert table["n"].sum() == 200


def test_top_ngrams_gives_the_same_sample_every_run():
    df = pl.DataFrame(many_notes(1_000))

    first = polars_eda.top_ngrams(df, ["note"], max_rows=100)
    second = polars_eda.top_ngrams(df, ["note"], max_rows=100)

    pd.testing.assert_frame_equal(second, first)


def test_top_ngrams_uses_all_rows_up_to_max_rows(capsys):
    polars_eda.top_ngrams(pl.DataFrame(many_notes(100)), ["note"], max_rows=100)

    out = capsys.readouterr().out
    assert "sample" not in out


# --- top_tfidf ---------------------------------------------------------------


def test_top_tfidf_gives_the_mean_weight_over_non_missing_rows_by_hand():
    table = polars_eda.top_tfidf(pl.DataFrame(COLOURS), ["note"])

    pd.testing.assert_frame_equal(table, colours_tfidf())


def test_top_tfidf_ties_go_to_the_ngram_that_sorts_first():
    table = polars_eda.top_tfidf(pl.DataFrame(PETS), ["note"])

    pd.testing.assert_frame_equal(table, pets_tfidf())


def test_top_tfidf_keeps_the_top_n_of_each_column():
    table = polars_eda.top_tfidf(pl.DataFrame(COLOURS), ["note"], top_n=1)

    pd.testing.assert_frame_equal(table, colours_tfidf().head(1))


def test_top_tfidf_with_no_words_left_returns_an_empty_table_with_its_columns():
    table = polars_eda.top_tfidf(pl.DataFrame(REVIEWS), ["tag", "reply"])

    pd.testing.assert_frame_equal(table, tfidf_table([]))


def test_top_tfidf_puts_several_columns_in_one_table():
    table = polars_eda.top_tfidf(pl.DataFrame(REVIEWS), ["tag", "topic"], stop_words=None)

    assert table["column"].tolist() == ["tag", "tag", "topic", "topic"]
    assert table["ngram"].tolist() == ["and", "the", "price", "outage"]


def test_top_tfidf_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        polars_eda.top_tfidf(pl.DataFrame(REVIEWS), ["review", "nots"])


def test_top_tfidf_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        polars_eda.top_tfidf(pl.DataFrame(REVIEWS), ["review", "score"])


def test_top_tfidf_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    polars_eda.top_tfidf(pl.DataFrame(PETS), ["note"])

    out = capsys.readouterr().out
    assert out.strip() == pets_tfidf_display().to_string().strip()


def test_top_tfidf_samples_a_frame_larger_than_max_rows(capsys):
    polars_eda.top_tfidf(pl.DataFrame(many_notes(1_000)), ["note"], max_rows=100)

    out = capsys.readouterr().out
    assert out.splitlines()[0] == "(sample of 100 of 1,000 rows)"


def test_top_tfidf_gives_the_same_sample_every_run():
    df = pl.DataFrame(many_notes(1_000))

    first = polars_eda.top_tfidf(df, ["note"], max_rows=100)
    second = polars_eda.top_tfidf(df, ["note"], max_rows=100)

    pd.testing.assert_frame_equal(second, first)


def test_top_tfidf_uses_all_rows_up_to_max_rows(capsys):
    polars_eda.top_tfidf(pl.DataFrame(many_notes(100)), ["note"], max_rows=100)

    out = capsys.readouterr().out
    assert "sample" not in out
