"""Tests for plot_numeric_by_target and target_rate_table in pandas_eda."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda


def drawn_panels():
    """The visible panels (axes) of the current figure, in drawing order."""
    return [ax for ax in plt.gcf().axes if ax.get_visible()]


def panel_titles():
    return [ax.get_title() for ax in drawn_panels()]


def test_plot_numeric_by_target_returns_mean_and_median_per_integer_class(
    by_target_pd, by_survived
):
    table = pandas_eda.plot_numeric_by_target(by_target_pd, "survived")

    pd.testing.assert_frame_equal(table, by_survived)


def test_plot_numeric_by_target_with_a_string_target_leaves_out_rows_where_it_is_missing(
    by_target_pd, by_klass
):
    # klass is missing in two rows, "second" has a single row, fare has gaps,
    # and the numeric column survived becomes a feature.
    table = pandas_eda.plot_numeric_by_target(by_target_pd, "klass")

    pd.testing.assert_frame_equal(table, by_klass)


@pytest.mark.parametrize("target", ["mean", "median"])
def test_plot_numeric_by_target_with_a_target_named_like_a_table_column(target):
    # Class 0 holds x 1 and 3, class 1 holds x 2 and 4.
    df = pd.DataFrame({target: [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]})

    table = pandas_eda.plot_numeric_by_target(df, target)

    expected = pd.DataFrame(
        {"feature": ["x", "x"], "class": [0, 1], "mean": [2.0, 3.0], "median": [2.0, 3.0]}
    )
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_draws_one_violin_panel_per_feature_never_the_target(
    by_target_pd,
):
    pandas_eda.plot_numeric_by_target(by_target_pd, "survived")

    assert panel_titles() == ["age", "fare"]
    assert [label.get_text() for label in drawn_panels()[0].get_xticklabels()] == ["0", "1"]


def test_plot_numeric_by_target_draws_no_class_for_a_missing_target(by_target_pd):
    pandas_eda.plot_numeric_by_target(by_target_pd, "klass")

    labels = [label.get_text() for label in drawn_panels()[0].get_xticklabels()]
    assert labels == ["first", "second", "third"]


def test_plot_numeric_by_target_restricts_plot_and_table_to_named_columns(
    by_target_pd, by_survived
):
    table = pandas_eda.plot_numeric_by_target(by_target_pd, "survived", columns=["fare"])

    assert panel_titles() == ["fare"]
    expected = by_survived[by_survived["feature"] == "fare"].reset_index(drop=True)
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
    by_target_pd, target, columns, message
):
    with pytest.raises(ValueError, match=message):
        pandas_eda.plot_numeric_by_target(by_target_pd, target, columns=columns)


def test_plot_numeric_by_target_with_no_numeric_features_displays_the_empty_table_and_draws_nothing(
    by_target_pd, capsys
):
    pandas_eda.plot_numeric_by_target(by_target_pd[["survived", "klass", "name"]], "survived")

    out = capsys.readouterr().out
    assert out.startswith("No numeric features to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []


def test_plot_numeric_by_target_with_no_rows_displays_the_empty_table_and_draws_nothing(
    by_target_pd, capsys
):
    pandas_eda.plot_numeric_by_target(by_target_pd.head(0), "survived")

    out = capsys.readouterr().out
    assert out.startswith("No rows to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []


def test_plot_numeric_by_target_on_an_all_missing_feature(by_target_pd):
    df = by_target_pd.assign(unrecorded=float("nan"))

    table = pandas_eda.plot_numeric_by_target(df, "survived", columns=["unrecorded"])

    assert panel_titles() == ["unrecorded (all missing)"]
    assert table["mean"].isna().all() and table["median"].isna().all()


# --- target_rate_table -------------------------------------------------------


def test_target_rate_table_shows_each_level_of_each_feature(rates_pd, rates_table):
    # Covers (other), (missing), numeric buckets, a numeric feature with few
    # values, a boolean feature, a skipped datetime, a dropped missing target
    # and a 0/1 target stored as floats. Worked by hand in data/target.py.
    table = pandas_eda.target_rate_table(rates_pd, "survived", top_n=2, n_buckets=3)

    pd.testing.assert_frame_equal(table, rates_table)


def test_target_rate_table_displays_the_table_it_returns(rates_pd, capsys):
    pandas_eda.target_rate_table(rates_pd, "survived")

    out = capsys.readouterr().out
    assert "target_rate" in out and "(all rows)" in out


def test_target_rate_table_with_columns_shows_only_those_features_in_that_order(
    rates_pd, rates_table
):
    table = pandas_eda.target_rate_table(
        rates_pd, "survived", columns=["sibsp", "deck"], top_n=2, n_buckets=3
    )

    expected = rates_table.loc[["(all rows)", "sibsp", "deck"]]
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_default_top_n_and_n_buckets(rates_pd, rate_table):
    # deck has 4 values, fewer than 10: B 3, C 3, then D and E with 1 each
    # (D sorts first), no (other). fare has 9 distinct values, not more than
    # 10, so each value is a level, written as text ("2.0").
    table = pandas_eda.target_rate_table(rates_pd, "survived", columns=["deck", "fare"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("deck", "B", 3, 30.0, 3, 1.0),
            ("deck", "C", 3, 30.0, 1, 1 / 3),
            ("deck", "D", 1, 10.0, 0, 0.0),
            ("deck", "E", 1, 10.0, 0, 0.0),
            ("deck", "(missing)", 2, 20.0, 1, 0.5),
            ("fare", "2.0", 1, 10.0, 1, 1.0),
            ("fare", "4.0", 1, 10.0, 1, 1.0),
            ("fare", "6.0", 1, 10.0, 1, 1.0),
            ("fare", "8.0", 1, 10.0, 1, 1.0),
            ("fare", "10.0", 1, 10.0, 0, 0.0),
            ("fare", "12.0", 1, 10.0, 1, 1.0),
            ("fare", "14.0", 1, 10.0, 0, 0.0),
            ("fare", "16.0", 1, 10.0, 0, 0.0),
            ("fare", "18.0", 1, 10.0, 0, 0.0),
            ("fare", "(missing)", 1, 10.0, 0, 0.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_shows_a_bucket_with_no_rows(empty_bucket_pd, rate_table):
    # Worked by hand in data/target.py: ties leave the middle bucket empty.
    table = pandas_eda.target_rate_table(empty_bucket_pd, "y", n_buckets=3)

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 8, 100.0, 4, 0.5),
            ("x", "(-0.001, 1.0]", 5, 62.5, 3, 0.6),
            ("x", "(1.0, 1.667]", 0, 0.0, 0, float("nan")),
            ("x", "(1.667, 9.0]", 3, 37.5, 1, 1 / 3),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_a_true_false_target(games_pd, rate_table):
    table = pandas_eda.target_rate_table(games_pd, "won")

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 4, 100.0, 3, 0.75),
            ("hand", "L", 2, 50.0, 2, 1.0),
            ("hand", "R", 2, 50.0, 1, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("target", ["deck", "sibsp", "fare"])
def test_target_rate_table_rejects_a_target_that_is_not_binary(rates_pd, target):
    # deck holds text, sibsp holds 0 1 2, fare holds other numbers.
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        pandas_eda.target_rate_table(rates_pd, target)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["deck", "cabin"], "'cabin' is not in the DataFrame"),
        ("survived", ["boarded"], "'boarded' is not a categorical or numeric feature"),
        ("survived", ["survived"], "'survived' is not a categorical or numeric feature"),
    ],
)
def test_target_rate_table_names_a_column_it_cannot_use(rates_pd, target, columns, message):
    with pytest.raises(ValueError, match=message):
        pandas_eda.target_rate_table(rates_pd, target, columns=columns)


def test_target_rate_table_on_an_empty_frame_shows_only_the_all_rows_row(rates_pd, rate_table):
    table = pandas_eda.target_rate_table(rates_pd.head(0), "survived")

    expected = rate_table([("(all rows)", "(all rows)", 0, float("nan"), 0, float("nan"))])
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_a_target_of_one_class_has_rates_of_zero(rates_pd, rates_table):
    # Every known target becomes 0; row 10's target stays missing.
    df = rates_pd.assign(survived=rates_pd["survived"] * 0)

    table = pandas_eda.target_rate_table(df, "survived", top_n=2, n_buckets=3)

    expected = rates_table.assign(n_positive=0, target_rate=0.0)
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_all_missing_features_shows_one_missing_level(rates_pd, rate_table):
    # cabin is text that is never present, weight a float that is always NaN.
    df = rates_pd.assign(cabin=None, weight=float("nan"))

    table = pandas_eda.target_rate_table(df, "survived", columns=["cabin", "weight"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("cabin", "(missing)", 10, 100.0, 5, 0.5),
            ("weight", "(missing)", 10, 100.0, 5, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_constant_features_shows_one_level(rates_pd, rate_table):
    df = rates_pd.assign(country="UK", seats=7)

    table = pandas_eda.target_rate_table(df, "survived", columns=["country", "seats"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("country", "UK", 10, 100.0, 5, 0.5),
            ("seats", "7", 10, 100.0, 5, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_a_single_row(rates_pd, rate_table):
    # Row 0: survived 1, deck B, fare 2.0, sibsp 0, alone True.
    table = pandas_eda.target_rate_table(rates_pd.head(1), "survived", top_n=2, n_buckets=3)

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 1, 100.0, 1, 1.0),
            ("deck", "B", 1, 100.0, 1, 1.0),
            ("fare", "2.0", 1, 100.0, 1, 1.0),
            ("sibsp", "0", 1, 100.0, 1, 1.0),
            ("alone", "True", 1, 100.0, 1, 1.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_no_features_left_shows_only_the_all_rows_row(
    rates_pd, rate_table
):
    # The datetime boarded is never a feature.
    table = pandas_eda.target_rate_table(rates_pd[["survived", "boarded"]], "survived")

    expected = rate_table([("(all rows)", "(all rows)", 10, 100.0, 5, 0.5)])
    pd.testing.assert_frame_equal(table, expected)
