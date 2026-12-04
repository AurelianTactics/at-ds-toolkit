"""Tests for plot_numeric_by_target in polars_eda."""

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda


def drawn_panels():
    """The visible panels (axes) of the current figure, in drawing order."""
    return [ax for ax in plt.gcf().axes if ax.get_visible()]


def panel_titles():
    return [ax.get_title() for ax in drawn_panels()]


def test_plot_numeric_by_target_returns_mean_and_median_per_integer_class(
    by_target_pl, by_survived
):
    table = polars_eda.plot_numeric_by_target(by_target_pl, "survived")

    pd.testing.assert_frame_equal(table, by_survived)


def test_plot_numeric_by_target_with_a_string_target_leaves_out_rows_where_it_is_missing(
    by_target_pl, by_klass
):
    # klass is missing in two rows, "second" has a single row, fare has a
    # null and a NaN, and the numeric column survived becomes a feature.
    table = polars_eda.plot_numeric_by_target(by_target_pl, "klass")

    pd.testing.assert_frame_equal(table, by_klass)


@pytest.mark.parametrize("target", ["mean", "median"])
def test_plot_numeric_by_target_with_a_target_named_like_a_table_column(target):
    # Class 0 holds x 1 and 3, class 1 holds x 2 and 4.
    df = pl.DataFrame({target: [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]})

    table = polars_eda.plot_numeric_by_target(df, target)

    expected = pd.DataFrame(
        {"feature": ["x", "x"], "class": [0, 1], "mean": [2.0, 3.0], "median": [2.0, 3.0]}
    )
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_draws_one_violin_panel_per_feature_never_the_target(
    by_target_pl,
):
    polars_eda.plot_numeric_by_target(by_target_pl, "survived")

    assert panel_titles() == ["age", "fare"]
    assert [label.get_text() for label in drawn_panels()[0].get_xticklabels()] == ["0", "1"]
    assert plt.gcf().get_suptitle() == ""


def test_plot_numeric_by_target_draws_no_class_for_a_missing_target(by_target_pl):
    polars_eda.plot_numeric_by_target(by_target_pl, "klass")

    labels = [label.get_text() for label in drawn_panels()[0].get_xticklabels()]
    assert labels == ["first", "second", "third"]


def test_plot_numeric_by_target_restricts_plot_and_table_to_named_columns(
    by_target_pl, by_survived
):
    table = polars_eda.plot_numeric_by_target(by_target_pl, "survived", columns=["fare"])

    assert panel_titles() == ["fare"]
    expected = by_survived[by_survived["feature"] == "fare"].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_samples_the_plot_but_not_the_table_of_a_large_frame():
    # 1,000 rows: x is the row number, the target is even (0) or odd (1).
    # Class 0 holds 0 2 ... 998, mean and median 499; class 1 holds
    # 1 3 ... 999, mean and median 500.
    df = pl.DataFrame({"x": list(range(1000)), "parity": [i % 2 for i in range(1000)]})

    table = polars_eda.plot_numeric_by_target(df, "parity", max_rows=100)

    assert plt.gcf().get_suptitle() == "sample of 100 of 1,000 rows"
    expected = pd.DataFrame(
        {"feature": ["x", "x"], "class": [0, 1], "mean": [499.0, 500.0], "median": [499.0, 500.0]}
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["age", "height"], "'height' is not in the DataFrame"),
        ("survived", ["name"], "'name' is not a numeric feature"),
        ("survived", ["survived"], "'survived' is not a numeric feature"),
    ],
)
def test_plot_numeric_by_target_names_a_column_it_cannot_use(
    by_target_pl, target, columns, message
):
    with pytest.raises(ValueError, match=message):
        polars_eda.plot_numeric_by_target(by_target_pl, target, columns=columns)


def test_plot_numeric_by_target_with_no_numeric_features_displays_the_empty_table_and_draws_nothing(
    by_target_pl, capsys
):
    polars_eda.plot_numeric_by_target(by_target_pl.select("survived", "klass", "name"), "survived")

    out = capsys.readouterr().out
    assert out.startswith("No numeric features to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []


def test_plot_numeric_by_target_with_no_rows_displays_the_empty_table_and_draws_nothing(
    by_target_pl, capsys
):
    polars_eda.plot_numeric_by_target(by_target_pl.head(0), "survived")

    out = capsys.readouterr().out
    assert out.startswith("No rows to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []


def test_plot_numeric_by_target_on_an_all_missing_feature(by_target_pl):
    df = by_target_pl.with_columns(unrecorded=pl.lit(None, dtype=pl.Float64))

    table = polars_eda.plot_numeric_by_target(df, "survived", columns=["unrecorded"])

    assert panel_titles() == ["unrecorded (all missing)"]
    assert table["mean"].isna().all() and table["median"].isna().all()
