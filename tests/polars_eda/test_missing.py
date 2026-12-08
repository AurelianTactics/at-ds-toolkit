"""Tests for missing_summary in polars_eda."""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda

from data.overview import PEOPLE, empty


def missing_table(rows):
    """Build an expected missing summary from (column, n_missing, pct_missing) rows."""
    return pd.DataFrame(
        {
            "n_missing": pd.Series([n for _, n, _ in rows], dtype="int64"),
            "pct_missing": pd.Series([pct for _, _, pct in rows], dtype="float64"),
        }
    ).set_axis(pd.Index([name for name, _, _ in rows], dtype="object"))


def test_missing_summary_lists_columns_with_missing_values_worst_first():
    summary = polars_eda.missing_summary(pl.DataFrame(PEOPLE))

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

    expected = missing_table([("score", 3, 50.0), ("code", 2, 200 / 6), ("label", 2, 200 / 6)])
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


def test_missing_summary_with_nothing_missing_is_empty():
    summary = polars_eda.missing_summary(pl.DataFrame(PEOPLE).select("name", "survived"))

    assert isinstance(summary, pd.DataFrame)
    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


def test_missing_summary_on_empty_dataframe_is_empty():
    summary = polars_eda.missing_summary(empty("polars"))

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


TOGETHER_COLUMNS = ["column_a", "column_b", "correlation", "n_both_missing"]


def test_top_missing_together_ranks_pairs_strongest_first_counting_sentinels(together_pl, together_with_sentinels):
    table = polars_eda.top_missing_together(together_pl, na_values=[-999])

    pd.testing.assert_frame_equal(table, together_with_sentinels)


def test_top_missing_together_gives_exactly_1_for_columns_missing_in_the_same_rows(together_pl):
    table = polars_eda.top_missing_together(together_pl, na_values=[-999])

    assert table.loc[0, "correlation"] == 1.0


def test_top_missing_together_counts_null_and_nan_in_a_float_column():
    df = pl.DataFrame({"x": [1.0, None, float("nan"), 4.0], "y": [None, 2.0, 3.0, 4.0]})

    table = polars_eda.top_missing_together(df)

    # x is missing in rows 1 and 2, y in row 0: (4*0 - 2*1) / sqrt(2*2*1*3) = -1/sqrt(3).
    assert table["n_both_missing"].tolist() == [0]
    assert table.loc[0, "correlation"] == pytest.approx(-(3**-0.5))


def test_top_missing_together_without_na_values_leaves_out_a_column_only_sentinels_make_missing(
    together_pl, together_without_sentinels
):
    table = polars_eda.top_missing_together(together_pl)

    pd.testing.assert_frame_equal(table, together_without_sentinels)


def test_top_missing_together_keeps_the_n_strongest_pairs(together_pl, together_with_sentinels):
    table = polars_eda.top_missing_together(together_pl, n=2, na_values=[-999])

    pd.testing.assert_frame_equal(table, together_with_sentinels.head(2))


def test_top_missing_together_displays_no_index_column_rounded_to_3_decimals(
    together_pl, together_without_sentinels, capsys, every_column_printed
):
    polars_eda.top_missing_together(together_pl)

    out = capsys.readouterr().out
    assert out.strip() == together_without_sentinels.round(3).to_string().strip()
    assert "-0.707" in out


def test_top_missing_together_with_one_column_left_is_empty(together_pl):
    table = polars_eda.top_missing_together(together_pl.select("id", "region", "flag", "gone"))

    assert isinstance(table, pd.DataFrame)
    assert table.empty
    assert list(table.columns) == TOGETHER_COLUMNS


def test_top_missing_together_on_empty_dataframe_is_empty():
    table = polars_eda.top_missing_together(empty("polars"))

    assert table.empty
    assert list(table.columns) == TOGETHER_COLUMNS


def test_top_missing_together_does_not_modify_the_input(together_pl):
    before = together_pl.clone()

    polars_eda.top_missing_together(together_pl, na_values=[-999])

    assert together_pl.equals(before)


def test_top_missing_together_finds_device_os_and_app_version_in_the_demo_data(churn_pl):
    table = polars_eda.top_missing_together(churn_pl)

    assert table.loc[0, ["column_a", "column_b"]].tolist() == ["device_os", "app_version"]
    assert table.loc[0, "correlation"] == 1.0
