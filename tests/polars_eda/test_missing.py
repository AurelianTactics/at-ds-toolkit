"""Tests for missing_summary in polars_eda."""

import pandas as pd
import polars as pl

from at_ds_toolkit.eda import polars_eda


def missing_table(rows):
    """Build an expected missing summary from (column, n_missing, pct_missing) rows."""
    return pd.DataFrame(
        {
            "n_missing": pd.Series([n for _, n, _ in rows], dtype="int64"),
            "pct_missing": pd.Series([pct for _, _, pct in rows], dtype="float64"),
        }
    ).set_axis(pd.Index([name for name, _, _ in rows], dtype="object"))


def test_missing_summary_lists_columns_with_missing_values_worst_first(people_pl):
    summary = polars_eda.missing_summary(people_pl)

    expected = missing_table([("notes", 10, 100.0), ("fare", 2, 20.0), ("age", 1, 10.0)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_counts_null_and_nan_in_a_float_column():
    df = pl.DataFrame({"x": [1.0, None, float("nan"), 4.0]})

    summary = polars_eda.missing_summary(df)

    pd.testing.assert_frame_equal(summary, missing_table([("x", 2, 50.0)]))


def test_missing_summary_displays_column_names_as_a_column_rounded_to_3_decimals(
    sentinels_pl, sentinels_display, capsys
):
    polars_eda.missing_summary(sentinels_pl, na_values=[-999, ""])

    out = capsys.readouterr().out
    assert out.strip() == sentinels_display.to_string().strip()
    assert "e+" not in out and "e-" not in out


def test_missing_summary_counts_sentinels_of_mixed_types(sentinels_pl):
    summary = polars_eda.missing_summary(sentinels_pl, na_values=[-999, ""])

    expected = missing_table(
        [("score", 3, 50.0), ("code", 2, 200 / 6), ("label", 2, 200 / 6)]
    )
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_without_na_values_ignores_sentinels(sentinels_pl):
    summary = polars_eda.missing_summary(sentinels_pl)

    expected = missing_table([("score", 2, 200 / 6), ("label", 1, 100 / 6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_never_applies_sentinels_to_a_boolean_column(sentinels_pl):
    summary = polars_eda.missing_summary(sentinels_pl.select("flag"), na_values=[True, False])

    assert summary.empty


def test_missing_summary_does_not_modify_the_input(sentinels_pl):
    before = sentinels_pl.clone()

    polars_eda.missing_summary(sentinels_pl)
    polars_eda.missing_summary(sentinels_pl, na_values=[-999, ""])

    assert sentinels_pl.equals(before)


def test_missing_summary_with_nothing_missing_is_empty(people_pl):
    summary = polars_eda.missing_summary(people_pl.select("name", "survived"))

    assert isinstance(summary, pd.DataFrame)
    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


def test_missing_summary_on_empty_dataframe_is_empty(empty_pl):
    summary = polars_eda.missing_summary(empty_pl)

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]
