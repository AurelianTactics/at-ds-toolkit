"""Tests for the text functions in polars_eda."""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda

from data.text import (
    COLOURS,
    MONEY_WORDS,
    NETWORK_WORDS,
    NOTES,
    PETS,
    REVIEWS,
    THIRDS,
    TOPICS,
    colours_tfidf,
    length_table,
    many_notes,
    ngram_table,
    notes_lengths,
    notes_lengths_display,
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


def test_text_length_summary_counts_characters_and_words_by_hand():
    summary = polars_eda.text_length_summary(pl.DataFrame(NOTES), ["note", "tag", "reply"])

    pd.testing.assert_frame_equal(summary, notes_lengths())


def test_text_length_summary_with_no_rows_has_a_row_per_column_with_n_0():
    summary = polars_eda.text_length_summary(pl.DataFrame(NOTES).head(0), ["note", "tag"])

    nothing = [0, 0] + [float("nan")] * 8
    pd.testing.assert_frame_equal(summary, length_table({"note": nothing, "tag": nothing}))


def test_text_length_summary_all_missing_float_column_has_n_0():
    df = pl.DataFrame({"note": [float("nan"), None, float("nan")]})

    summary = polars_eda.text_length_summary(df, ["note"])

    pd.testing.assert_frame_equal(summary, length_table({"note": [0, 0] + [float("nan")] * 8}))


def test_text_length_summary_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        polars_eda.text_length_summary(pl.DataFrame(NOTES), ["note", "nots"])


def test_text_length_summary_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        polars_eda.text_length_summary(pl.DataFrame(NOTES), ["note", "score"])


def test_text_length_summary_column_of_categories_raises():
    df = pl.DataFrame({"note": pl.Series(["late", "lost"], dtype=pl.Categorical)})

    with pytest.raises(ValueError, match="'note' is not a text column"):
        polars_eda.text_length_summary(df, ["note"])


def test_text_length_summary_displays_column_names_as_a_column_rounded_to_3_decimals(every_column_printed, capsys):
    polars_eda.text_length_summary(pl.DataFrame(NOTES), ["note", "tag", "reply"])

    out = capsys.readouterr().out
    assert out.strip() == notes_lengths_display().to_string().strip()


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


# --- nmf_topics --------------------------------------------------------------


def topic_with(table, ngram):
    """Return the one row of an nmf_topics table whose n-grams include ngram."""
    rows = table[table["ngrams"].str.split(", ").apply(lambda ngrams: ngram in ngrams)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_nmf_topics_finds_two_groups_that_share_no_words():
    table = polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=2)

    assert isinstance(table, pd.DataFrame)
    assert table.columns.tolist() == ["column", "topic", "ngrams", "n_rows", "pct_rows"]
    assert table.index.tolist() == [0, 1]
    assert table["column"].tolist() == ["note", "note"]
    assert table["topic"].tolist() == [1, 2]
    money = topic_with(table, "price")
    network = topic_with(table, "outage")
    assert set(money["ngrams"].split(", ")) == MONEY_WORDS
    assert set(network["ngrams"].split(", ")) == NETWORK_WORDS
    assert (money["n_rows"], money["pct_rows"]) == (6, pytest.approx(50.0))
    assert (network["n_rows"], network["pct_rows"]) == (4, pytest.approx(100 * 4 / 12))


def test_nmf_topics_rows_with_no_weight_on_any_topic_belong_to_none():
    # 12 non-missing rows, but "the" and "lonely" have no n-gram kept.
    table = polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=2)

    assert table["n_rows"].sum() == 10


def test_nmf_topics_gives_the_same_table_on_a_second_run():
    df = pl.DataFrame(TOPICS)

    first = polars_eda.nmf_topics(df, ["note"], n_topics=3)

    second = polars_eda.nmf_topics(df, ["note"], n_topics=3)

    pd.testing.assert_frame_equal(first, second)


def test_nmf_topics_lists_the_strongest_ngrams_first_and_keeps_the_top_n():
    # "price" is in all 6 money rows, "refund" in 4 and "charge" in 2.
    table = polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=2, top_n=2)

    assert topic_with(table, "price")["ngrams"] == "price, refund"


def test_nmf_topics_with_n_2_gives_topics_of_word_pairs():
    # Pairs in 2 rows or more: "price refund" (rows 1, 2, 5), "outage network" (7, 10), "network signal" (8, 10).
    table = polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=2, n=2)

    pairs = {pair for ngrams in table["ngrams"] for pair in ngrams.split(", ")}
    assert pairs == {"price refund", "outage network", "network signal"}


def test_nmf_topics_puts_several_columns_in_one_table():
    df = pl.DataFrame(TOPICS).with_columns(again=pl.col("note"))

    table = polars_eda.nmf_topics(df, ["note", "again"], n_topics=2)

    assert table.index.tolist() == [0, 1, 2, 3]
    assert table["column"].tolist() == ["note", "note", "again", "again"]
    assert table["topic"].tolist() == [1, 2, 1, 2]


def test_nmf_topics_column_with_fewer_rows_than_topics_raises():
    # 12 non-missing rows.
    with pytest.raises(ValueError, match="'note' has too few rows or n-grams for 13 topics"):
        polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=13)


def test_nmf_topics_column_with_fewer_ngrams_than_topics_raises():
    # 6 words are kept: "lonely" is in 1 row only.
    with pytest.raises(ValueError, match="'note' has too few rows or n-grams for 7 topics"):
        polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=7)


def test_nmf_topics_all_missing_column_raises():
    df = pl.DataFrame({"note": [None] * 3})

    with pytest.raises(ValueError, match="'note' has too few rows or n-grams"):
        polars_eda.nmf_topics(df, ["note"], n_topics=1)


def test_nmf_topics_unknown_column_raises():
    with pytest.raises(ValueError, match="'nots'"):
        polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note", "nots"], n_topics=2)


def test_nmf_topics_column_that_does_not_hold_strings_raises():
    with pytest.raises(ValueError, match="'score' is not a text column"):
        polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note", "score"], n_topics=2)


def test_nmf_topics_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    polars_eda.nmf_topics(pl.DataFrame(TOPICS), ["note"], n_topics=2)

    out = capsys.readouterr().out
    assert "33.333" in out
    assert "33.3333" not in out


def test_nmf_topics_samples_a_frame_larger_than_max_rows(capsys):
    polars_eda.nmf_topics(pl.DataFrame(many_notes(1_000)), ["note"], n_topics=5, max_rows=100)

    out = capsys.readouterr().out
    assert out.splitlines()[0] == "(sample of 100 of 1,000 rows)"


def test_nmf_topics_counts_only_the_sampled_rows():
    table = polars_eda.nmf_topics(pl.DataFrame(many_notes(1_000)), ["note"], n_topics=5, max_rows=100)

    # Out of 100 sampled rows, each row is 1% of rows.
    assert table["n_rows"].sum() <= 100
    assert table["pct_rows"].tolist() == pytest.approx(table["n_rows"].tolist())


def test_nmf_topics_gives_the_same_sample_every_run():
    df = pl.DataFrame(many_notes(1_000))

    first = polars_eda.nmf_topics(df, ["note"], n_topics=5, max_rows=100)
    second = polars_eda.nmf_topics(df, ["note"], n_topics=5, max_rows=100)

    pd.testing.assert_frame_equal(second, first)


def test_nmf_topics_uses_all_rows_up_to_max_rows(capsys):
    polars_eda.nmf_topics(pl.DataFrame(many_notes(100)), ["note"], n_topics=5, max_rows=100)

    out = capsys.readouterr().out
    assert "sample" not in out
