"""Tests for top_correlations and plot_correlation_heatmap in pandas_eda."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda


# --- top_correlations ---------------------------------------------------------


def correlation_table(rows):
    """The expected top_correlations table: one (column_a, column_b, correlation) per row."""
    table = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return table.astype({"correlation": "float64"})


def test_top_correlations_perfect_positive_pair():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})

    summary = pandas_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_strong_negative_outranks_weaker_positive(ranked_pd):
    summary = pandas_eda.top_correlations(ranked_pd)

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7), ("x", "pos", 0.6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_n_smaller_than_the_number_of_pairs_keeps_the_strongest(ranked_pd):
    summary = pandas_eda.top_correlations(ranked_pd, n=2)

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_n_larger_than_the_number_of_pairs_gives_every_pair(ranked_pd):
    summary = pandas_eda.top_correlations(ranked_pd, n=50)

    assert len(summary) == 3


def test_top_correlations_leaves_out_a_constant_column():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "constant": [5, 5, 5, 5], "y": [2, 4, 6, 8]})

    summary = pandas_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_leaves_out_a_pair_present_together_in_only_one_row():
    # "early" and "late" share only row 2, so their correlation is undefined.
    nan = float("nan")
    df = pd.DataFrame({"early": [1, 2, 3, nan], "late": [nan, nan, 5, 4], "x": [1, 2, 3, 4]})

    summary = pandas_eda.top_correlations(df)

    expected = correlation_table([("early", "x", 1.0), ("late", "x", -1.0)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_perfect_negative_pair():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [8, 6, 4, 2]})

    summary = pandas_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", -1.0)]))


def test_top_correlations_uses_the_rows_where_both_values_are_present(gaps_pd):
    summary = pandas_eda.top_correlations(gaps_pd)

    expected = correlation_table(
        [("x", "z", -1.0), ("y", "z", -9.5 / (13 * 8.75) ** 0.5), ("x", "y", 0.6)]
    )
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_ignores_boolean_and_string_columns():
    df = pd.DataFrame(
        {
            "flag": [False, False, True, True],
            "x": [1, 2, 3, 4],
            "city": ["Oslo", "Rome", "Lima", "Kyiv"],
            "y": [1.0, 3.0, 2.0, 4.0],
        }
    )

    summary = pandas_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 0.8)]))


@pytest.mark.parametrize(
    "columns",
    [
        {"x": [1, 2, 3, 4]},
        {"x": [1, 2, 3, 4], "constant": [5, 5, 5, 5], "city": ["a", "b", "c", "d"]},
        {"flag": [True, False, True, False], "city": ["a", "b", "c", "d"]},
    ],
    ids=["one numeric column", "other numeric column constant", "no numeric columns"],
)
def test_top_correlations_with_fewer_than_two_usable_columns_is_empty(columns):
    summary = pandas_eda.top_correlations(pd.DataFrame(columns))

    pd.testing.assert_frame_equal(summary, correlation_table([]))


def test_top_correlations_with_no_rows_is_empty(ranked_pd):
    summary = pandas_eda.top_correlations(ranked_pd.head(0))

    pd.testing.assert_frame_equal(summary, correlation_table([]))


def test_top_correlations_displays_the_table_rounded_to_3_decimals(
    gaps_pd, gaps_display, capsys
):
    pandas_eda.top_correlations(gaps_pd)

    out = capsys.readouterr().out
    assert out.strip() == gaps_display.to_string().strip()
    assert "e+" not in out and "e-" not in out


# --- top_correlations with method="spearman" ----------------------------------


def test_top_correlations_spearman_is_1_for_a_curved_but_steadily_rising_pair(curved_pd):
    summary = pandas_eda.top_correlations(curved_pd, method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "cube", 1.0)]))


def test_top_correlations_pearson_is_below_1_for_a_curved_pair(curved_pd):
    summary = pandas_eda.top_correlations(curved_pd, method="pearson")

    expected = correlation_table([("x", "cube", 304 / (10 * 10390) ** 0.5)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_spearman_gives_tied_values_their_average_rank(ties_pd):
    summary = pandas_eda.top_correlations(ties_pd, method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "tied", 3 / 10**0.5)]))


def test_top_correlations_spearman_ranks_within_the_rows_where_both_values_are_present(
    rank_gaps_pd,
):
    summary = pandas_eda.top_correlations(rank_gaps_pd, method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("a", "b", 1.0)]))


def test_top_correlations_spearman_equals_pearson_on_columns_that_are_already_ranks(ranked_pd):
    summary = pandas_eda.top_correlations(ranked_pd, method="spearman")

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7), ("x", "pos", 0.6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_spearman_leaves_out_a_constant_column():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "constant": [5, 5, 5, 5], "y": [1, 4, 9, 16]})

    summary = pandas_eda.top_correlations(df, method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_with_an_unknown_method_raises_naming_it(ranked_pd):
    with pytest.raises(ValueError, match="kendall"):
        pandas_eda.top_correlations(ranked_pd, method="kendall")


# --- plot_correlation_heatmap -------------------------------------------------


@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("frame", ["ranked_pd", "gaps_pd", "people_pd", "numbers_pd"])
def test_plot_correlation_heatmap_draws_and_returns_nothing(frame, method, cluster, request):
    df = request.getfixturevalue(frame)

    assert pandas_eda.plot_correlation_heatmap(df, method=method, cluster=cluster) is None


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_plot_correlation_heatmap_title_names_the_method(ranked_pd, method):
    pandas_eda.plot_correlation_heatmap(ranked_pd, method=method)

    assert plt.gcf().axes[0].get_title() == f"{method.capitalize()} correlation"


def test_plot_correlation_heatmap_with_an_unknown_method_raises_naming_it(ranked_pd):
    with pytest.raises(ValueError, match="kendall"):
        pandas_eda.plot_correlation_heatmap(ranked_pd, method="kendall")


def test_plot_correlation_heatmap_puts_columns_that_go_together_side_by_side(
    side_by_side_pd, heatmap_order
):
    pandas_eda.plot_correlation_heatmap(side_by_side_pd)

    order = heatmap_order()
    assert sorted(order) == ["a", "c", "zigzag"]
    assert abs(order.index("a") - order.index("c")) == 1


def test_plot_correlation_heatmap_without_cluster_keeps_dataset_order(side_by_side_pd, heatmap_order):
    pandas_eda.plot_correlation_heatmap(side_by_side_pd, cluster=False)

    assert heatmap_order() == ["a", "zigzag", "c"]


def test_plot_correlation_heatmap_draws_the_same_values_in_either_order(
    side_by_side_pd, heatmap_values
):
    pandas_eda.plot_correlation_heatmap(side_by_side_pd, cluster=False)
    in_dataset_order = heatmap_values()
    pandas_eda.plot_correlation_heatmap(side_by_side_pd, cluster=True)

    # -0.293, -0.098 and 0.943 (see data/correlations.py), each pair once.
    assert heatmap_values() == in_dataset_order == ["-0.10", "-0.29", "0.94"]


def test_plot_correlation_heatmap_orders_columns_with_an_undefined_pair(heatmap_order):
    # "early" and "late" share only row 2, so their correlation is undefined.
    nan = float("nan")
    df = pd.DataFrame({"early": [1, 2, 3, nan], "late": [nan, nan, 5, 4], "x": [1, 2, 3, 4]})

    pandas_eda.plot_correlation_heatmap(df)

    assert sorted(heatmap_order()) == ["early", "late", "x"]


def test_plot_correlation_heatmap_puts_tenure_months_beside_tenure_years_in_the_demo_data(
    churn_pd, heatmap_order
):
    pandas_eda.plot_correlation_heatmap(churn_pd)

    order = heatmap_order()
    assert abs(order.index("tenure_months") - order.index("tenure_years")) == 1


@pytest.mark.parametrize(
    "frame", ["empty_pd", "single_row_pd"], ids=["no rows", "one row"]
)
def test_plot_correlation_heatmap_with_no_rows_to_correlate_prints_a_message(
    frame, request, capsys
):
    pandas_eda.plot_correlation_heatmap(request.getfixturevalue(frame))

    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    assert plt.get_fignums() == []


def test_plot_correlation_heatmap_with_one_numeric_column_prints_a_message(capsys):
    df = pd.DataFrame({"x": [1, 2, 3], "constant": [4, 4, 4], "city": ["a", "b", "c"]})

    pandas_eda.plot_correlation_heatmap(df)

    assert len(capsys.readouterr().out.strip().splitlines()) == 1
