"""Tests for text_length_summary in polars_eda."""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda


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
