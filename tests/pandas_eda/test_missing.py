"""Tests for missing_summary in pandas_eda."""

import pandas as pd

from at_ds_toolkit.eda import pandas_eda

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
    summary = pandas_eda.missing_summary(pd.DataFrame(PEOPLE))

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

    expected = missing_table([("score", 3, 50.0), ("code", 2, 200 / 6), ("label", 2, 200 / 6)])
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


def test_missing_summary_with_nothing_missing_is_empty():
    summary = pandas_eda.missing_summary(pd.DataFrame(PEOPLE)[["name", "survived"]])

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


def test_missing_summary_on_empty_dataframe_is_empty():
    summary = pandas_eda.missing_summary(empty("pandas"))

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


TOGETHER_COLUMNS = ["column_a", "column_b", "correlation", "n_both_missing"]


def test_top_missing_together_ranks_pairs_strongest_first_counting_sentinels(together_pd, together_with_sentinels):
    table = pandas_eda.top_missing_together(together_pd, na_values=[-999])

    pd.testing.assert_frame_equal(table, together_with_sentinels)


def test_top_missing_together_gives_exactly_1_for_columns_missing_in_the_same_rows(together_pd):
    table = pandas_eda.top_missing_together(together_pd, na_values=[-999])

    assert table.loc[0, "correlation"] == 1.0


def test_top_missing_together_without_na_values_leaves_out_a_column_only_sentinels_make_missing(
    together_pd, together_without_sentinels
):
    table = pandas_eda.top_missing_together(together_pd)

    pd.testing.assert_frame_equal(table, together_without_sentinels)


def test_top_missing_together_keeps_the_n_strongest_pairs(together_pd, together_with_sentinels):
    table = pandas_eda.top_missing_together(together_pd, n=2, na_values=[-999])

    pd.testing.assert_frame_equal(table, together_with_sentinels.head(2))


def test_top_missing_together_displays_no_index_column_rounded_to_3_decimals(
    together_pd, together_without_sentinels, capsys, every_column_printed
):
    pandas_eda.top_missing_together(together_pd)

    out = capsys.readouterr().out
    assert out.strip() == together_without_sentinels.round(3).to_string().strip()
    assert "-0.707" in out


def test_top_missing_together_with_one_column_left_is_empty(together_pd):
    table = pandas_eda.top_missing_together(together_pd[["id", "region", "flag", "gone"]])

    assert table.empty
    assert list(table.columns) == TOGETHER_COLUMNS


def test_top_missing_together_on_empty_dataframe_is_empty():
    table = pandas_eda.top_missing_together(empty("pandas"))

    assert table.empty
    assert list(table.columns) == TOGETHER_COLUMNS


def test_top_missing_together_does_not_modify_the_input(together_pd):
    before = together_pd.copy()

    pandas_eda.top_missing_together(together_pd, na_values=[-999])

    pd.testing.assert_frame_equal(together_pd, before)


def test_top_missing_together_finds_device_os_and_app_version_in_the_demo_data(churn_pd):
    table = pandas_eda.top_missing_together(churn_pd)

    assert table.loc[0, ["column_a", "column_b"]].tolist() == ["device_os", "app_version"]
    assert table.loc[0, "correlation"] == 1.0
