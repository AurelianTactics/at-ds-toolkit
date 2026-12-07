"""Parity tests for text_length_summary.

The same data fed to both packages gives the same summary. Floats are
compared with pandas' default tolerance.
"""

import pandas as pd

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
