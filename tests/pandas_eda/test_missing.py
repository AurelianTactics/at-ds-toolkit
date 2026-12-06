"""Tests for missing_summary in pandas_eda."""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda


def missing_table(rows):
    """Build an expected missing summary from (column, n_missing, pct_missing) rows."""
    return pd.DataFrame(
        {
            "n_missing": pd.Series([n for _, n, _ in rows], dtype="int64"),
            "pct_missing": pd.Series([pct for _, _, pct in rows], dtype="float64"),
        }
    ).set_axis(pd.Index([name for name, _, _ in rows], dtype="object"))


def test_missing_summary_lists_columns_with_missing_values_worst_first(people_pd):
    summary = pandas_eda.missing_summary(people_pd)

    expected = missing_table([("notes", 10, 100.0), ("fare", 2, 20.0), ("age", 1, 10.0)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_displays_column_names_as_a_column_rounded_to_3_decimals(
    sentinels_pd, sentinels_display, capsys
):
    pandas_eda.missing_summary(sentinels_pd, na_values=[-999, ""])

    out = capsys.readouterr().out
    assert out.strip() == sentinels_display.to_string().strip()
    assert "e+" not in out and "e-" not in out


def test_missing_summary_counts_sentinels_of_mixed_types(sentinels_pd):
    summary = pandas_eda.missing_summary(sentinels_pd, na_values=[-999, ""])

    expected = missing_table(
        [("score", 3, 50.0), ("code", 2, 200 / 6), ("label", 2, 200 / 6)]
    )
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_without_na_values_ignores_sentinels(sentinels_pd):
    summary = pandas_eda.missing_summary(sentinels_pd)

    expected = missing_table([("score", 2, 200 / 6), ("label", 1, 100 / 6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_never_applies_sentinels_to_a_boolean_column(sentinels_pd):
    summary = pandas_eda.missing_summary(sentinels_pd[["flag"]], na_values=[True, False])

    assert summary.empty


def test_missing_summary_does_not_modify_the_input(sentinels_pd):
    before = sentinels_pd.copy()

    pandas_eda.missing_summary(sentinels_pd)
    pandas_eda.missing_summary(sentinels_pd, na_values=[-999, ""])

    pd.testing.assert_frame_equal(sentinels_pd, before)


def test_missing_summary_with_nothing_missing_is_empty(people_pd):
    summary = pandas_eda.missing_summary(people_pd[["name", "survived"]])

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


def test_missing_summary_on_empty_dataframe_is_empty(empty_pd):
    summary = pandas_eda.missing_summary(empty_pd)

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]
