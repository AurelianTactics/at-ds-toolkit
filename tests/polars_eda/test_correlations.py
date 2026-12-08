"""Tests for the correlation and association functions in polars_eda."""

from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda

from data.correlations import (
    APART,
    ASSOCIATED,
    BUCKETED,
    BUCKETED_COUNTS,
    CURVED,
    GAPS,
    RANK_GAPS,
    RANKED,
    SIDE_BY_SIDE,
    TIES,
    gaps_display,
)
from data.overview import PEOPLE, empty, single_row
from data.summaries import NUMBERS

# --- top_correlations ---------------------------------------------------------


def correlation_table(rows):
    """The expected top_correlations table: one (column_a, column_b, correlation) per row."""
    table = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    return table.astype({"correlation": "float64"})


def test_top_correlations_perfect_positive_pair():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})

    summary = polars_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_strong_negative_outranks_weaker_positive():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED))

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7), ("x", "pos", 0.6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_n_smaller_than_the_number_of_pairs_keeps_the_strongest():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED), n=2)

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_n_larger_than_the_number_of_pairs_gives_every_pair():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED), n=50)

    assert len(summary) == 3


def test_top_correlations_leaves_out_a_constant_column():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "constant": [5, 5, 5, 5], "y": [2, 4, 6, 8]})

    summary = polars_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_leaves_out_a_pair_present_together_in_only_one_row():
    # "early" and "late" share only row 2, so their correlation is undefined.
    df = pl.DataFrame({"early": [1, 2, 3, None], "late": [None, None, 5, 4], "x": [1, 2, 3, 4]})

    summary = polars_eda.top_correlations(df)

    expected = correlation_table([("early", "x", 1.0), ("late", "x", -1.0)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_leaves_out_a_pair_never_present_together():
    df = pl.DataFrame({"early": [1.0, 2.0, None, None], "late": [None, None, 3.0, 4.0]})

    summary = polars_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([]))


def test_top_correlations_perfect_negative_pair():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "y": [8, 6, 4, 2]})

    summary = polars_eda.top_correlations(df)

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", -1.0)]))


def test_top_correlations_uses_the_rows_where_both_values_are_present():
    summary = polars_eda.top_correlations(pl.DataFrame(GAPS))

    expected = correlation_table([("x", "z", -1.0), ("y", "z", -9.5 / (13 * 8.75) ** 0.5), ("x", "y", 0.6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_ignores_boolean_and_string_columns():
    df = pl.DataFrame(
        {
            "flag": [False, False, True, True],
            "x": [1, 2, 3, 4],
            "city": ["Oslo", "Rome", "Lima", "Kyiv"],
            "y": [1.0, 3.0, 2.0, 4.0],
        }
    )

    summary = polars_eda.top_correlations(df)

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
    summary = polars_eda.top_correlations(pl.DataFrame(columns))

    pd.testing.assert_frame_equal(summary, correlation_table([]))


def test_top_correlations_with_no_rows_is_empty():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED).head(0))

    pd.testing.assert_frame_equal(summary, correlation_table([]))


def test_top_correlations_returns_a_pandas_table():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED))

    assert isinstance(summary, pd.DataFrame)


def test_top_correlations_displays_the_table_rounded_to_3_decimals(capsys):
    polars_eda.top_correlations(pl.DataFrame(GAPS))

    out = capsys.readouterr().out
    assert out.strip() == gaps_display().to_string().strip()
    assert "e+" not in out and "e-" not in out


# --- top_correlations with method="spearman" ----------------------------------


def test_top_correlations_spearman_is_1_for_a_curved_but_steadily_rising_pair():
    summary = polars_eda.top_correlations(pl.DataFrame(CURVED), method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "cube", 1.0)]))


def test_top_correlations_pearson_is_below_1_for_a_curved_pair():
    summary = polars_eda.top_correlations(pl.DataFrame(CURVED), method="pearson")

    expected = correlation_table([("x", "cube", 304 / (10 * 10390) ** 0.5)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_spearman_gives_tied_values_their_average_rank():
    summary = polars_eda.top_correlations(pl.DataFrame(TIES), method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "tied", 3 / 10**0.5)]))


def test_top_correlations_spearman_ranks_within_the_rows_where_both_values_are_present():
    summary = polars_eda.top_correlations(pl.DataFrame(RANK_GAPS), method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("a", "b", 1.0)]))


def test_top_correlations_spearman_equals_pearson_on_columns_that_are_already_ranks():
    summary = polars_eda.top_correlations(pl.DataFrame(RANKED), method="spearman")

    expected = correlation_table([("x", "neg", -0.9), ("pos", "neg", -0.7), ("x", "pos", 0.6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_correlations_spearman_leaves_out_a_constant_column():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "constant": [5, 5, 5, 5], "y": [1, 4, 9, 16]})

    summary = polars_eda.top_correlations(df, method="spearman")

    pd.testing.assert_frame_equal(summary, correlation_table([("x", "y", 1.0)]))


def test_top_correlations_with_an_unknown_method_raises_naming_it():
    with pytest.raises(ValueError, match="kendall"):
        polars_eda.top_correlations(pl.DataFrame(RANKED), method="kendall")


# --- plot_correlation_heatmap -------------------------------------------------


@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("data", [pytest.param(RANKED, id="ranked"), pytest.param(GAPS, id="gaps")])
def test_plot_correlation_heatmap_draws_and_returns_nothing(data, method, cluster, shown_figures):
    assert polars_eda.plot_correlation_heatmap(pl.DataFrame(data), method=method, cluster=cluster) is None


@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_plot_correlation_heatmap_draws_and_returns_nothing_on_people(method, cluster, shown_figures):
    assert polars_eda.plot_correlation_heatmap(pl.DataFrame(PEOPLE), method=method, cluster=cluster) is None


@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_plot_correlation_heatmap_draws_and_returns_nothing_on_numbers(method, cluster, shown_figures):
    assert polars_eda.plot_correlation_heatmap(pl.DataFrame(NUMBERS), method=method, cluster=cluster) is None


def test_plot_correlation_heatmap_shows_one_figure_and_closes_it(shown_figures):
    polars_eda.plot_correlation_heatmap(pl.DataFrame(RANKED))

    assert len(shown_figures) == 1
    assert plt.get_fignums() == []


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_plot_correlation_heatmap_title_names_the_method(method, shown_figures):
    polars_eda.plot_correlation_heatmap(pl.DataFrame(RANKED), method=method)

    # The heatmap, then its colour bar.
    assert shown_figures[0]["titles"][0] == f"{method.capitalize()} correlation"


def test_plot_correlation_heatmap_with_an_unknown_method_raises_naming_it():
    with pytest.raises(ValueError, match="kendall"):
        polars_eda.plot_correlation_heatmap(pl.DataFrame(RANKED), method="kendall")


def test_plot_correlation_heatmap_puts_columns_that_go_together_side_by_side(shown_figures, shown_heatmap):
    polars_eda.plot_correlation_heatmap(pl.DataFrame(SIDE_BY_SIDE))

    order, _ = shown_heatmap(shown_figures[0])
    assert sorted(order) == ["a", "c", "zigzag"]
    assert abs(order.index("a") - order.index("c")) == 1


def test_plot_correlation_heatmap_without_cluster_keeps_dataset_order(shown_figures, shown_heatmap):
    polars_eda.plot_correlation_heatmap(pl.DataFrame(SIDE_BY_SIDE), cluster=False)

    order, _ = shown_heatmap(shown_figures[0])
    assert order == ["a", "zigzag", "c"]


def test_plot_correlation_heatmap_draws_the_same_values_in_either_order(shown_figures, shown_heatmap):
    df = pl.DataFrame(SIDE_BY_SIDE)

    polars_eda.plot_correlation_heatmap(df, cluster=False)
    polars_eda.plot_correlation_heatmap(df, cluster=True)

    _, in_dataset_order = shown_heatmap(shown_figures[0])
    _, clustered = shown_heatmap(shown_figures[1])
    # -0.293, -0.098 and 0.943 (see data/correlations.py), each pair once.
    assert clustered == in_dataset_order == ["-0.10", "-0.29", "0.94"]


def test_plot_correlation_heatmap_orders_columns_with_an_undefined_pair(shown_figures, shown_heatmap):
    # "early" and "late" share only row 2, so their correlation is undefined.
    df = pl.DataFrame({"early": [1, 2, 3, None], "late": [None, None, 5, 4], "x": [1, 2, 3, 4]})

    polars_eda.plot_correlation_heatmap(df)

    order, _ = shown_heatmap(shown_figures[0])
    assert sorted(order) == ["early", "late", "x"]


def test_plot_correlation_heatmap_puts_tenure_months_beside_tenure_years_in_the_demo_data(
    churn_pl, shown_figures, shown_heatmap
):
    polars_eda.plot_correlation_heatmap(churn_pl)

    order, _ = shown_heatmap(shown_figures[0])
    assert abs(order.index("tenure_months") - order.index("tenure_years")) == 1


@pytest.mark.parametrize("data", [pytest.param(empty, id="no rows"), pytest.param(single_row, id="one row")])
def test_plot_correlation_heatmap_with_no_rows_to_correlate_prints_a_message(data, capsys):
    polars_eda.plot_correlation_heatmap(data("polars"))

    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    assert plt.get_fignums() == []


def test_plot_correlation_heatmap_with_one_numeric_column_prints_a_message(capsys):
    df = pl.DataFrame({"x": [1, 2, 3], "constant": [4, 4, 4], "city": ["a", "b", "c"]})

    polars_eda.plot_correlation_heatmap(df)

    assert len(capsys.readouterr().out.strip().splitlines()) == 1


# --- top_associations ---------------------------------------------------------


def association_table(rows):
    """The expected top_associations table: one (column_a, column_b, cramers_v) per row."""
    table = pd.DataFrame(rows, columns=["column_a", "column_b", "cramers_v"])
    return table.astype({"cramers_v": "float64"})


def test_top_associations_ranks_every_pair_strongest_first_ties_in_dataset_order():
    summary = polars_eda.top_associations(pl.DataFrame(ASSOCIATED))

    third = (1 / 3) ** 0.5
    expected = association_table(
        [
            ("a", "copy", 1.0),
            ("a", "num", third),
            ("copy", "num", third),
            ("a", "constant", 0.0),
            ("copy", "constant", 0.0),
            ("num", "constant", 0.0),
        ]
    )
    pd.testing.assert_frame_equal(summary, expected)


def test_top_associations_is_cramers_v_of_the_pairs_cross_table():
    df = pl.DataFrame(BUCKETED)

    counts = polars_eda.cross_table(df, "city", "age", percent=None, top_n=1, n_buckets=2)

    summary = polars_eda.top_associations(df, top_n=1, n_buckets=2)

    # The cross table's counts (see data/correlations.py), (other) and (missing) included ...
    assert list(counts.index) == ["Oslo", "(other)", "(missing)"]
    assert counts.drop(columns="n").to_numpy().tolist() == BUCKETED_COUNTS
    # ... give chi-square 4/3 over 6 rows: V = sqrt((4/3) / 6) = sqrt(2) / 3.
    pd.testing.assert_frame_equal(summary, association_table([("city", "age", 2**0.5 / 3)]))


def test_top_associations_counts_nan_as_missing():
    # num's NaN is a (missing) level, as in pandas: against a, x has 1.0 and
    # (missing), y has 1.0 twice, which scores sqrt(1/3) as in ASSOCIATED.
    df = pl.DataFrame({"a": ["x", "x", "y", "y"], "num": [1.0, float("nan"), 1.0, 1.0]})

    summary = polars_eda.top_associations(df)

    pd.testing.assert_frame_equal(summary, association_table([("a", "num", (1 / 3) ** 0.5)]))


def test_top_associations_n_smaller_than_the_number_of_pairs_keeps_the_strongest():
    summary = polars_eda.top_associations(pl.DataFrame(ASSOCIATED), n=2)

    expected = association_table([("a", "copy", 1.0), ("a", "num", (1 / 3) ** 0.5)])
    pd.testing.assert_frame_equal(summary, expected)


def test_top_associations_an_all_missing_column_scores_0():
    df = pl.DataFrame({"a": ["x", "x", "y", "y"], "gone": [None, None, None, None]})

    summary = polars_eda.top_associations(df)

    pd.testing.assert_frame_equal(summary, association_table([("a", "gone", 0.0)]))


@pytest.mark.parametrize(
    "columns",
    [
        {"a": ["x", "y"]},
        {"a": ["x", "y"], "when": [date(2024, 1, 1), date(2024, 2, 1)]},
    ],
    ids=["one column", "the other column a date"],
)
def test_top_associations_with_fewer_than_two_usable_columns_is_empty(columns):
    summary = polars_eda.top_associations(pl.DataFrame(columns))

    pd.testing.assert_frame_equal(summary, association_table([]))


def test_top_associations_with_no_rows_scores_every_pair_0():
    summary = polars_eda.top_associations(pl.DataFrame(ASSOCIATED).head(0))

    assert summary["cramers_v"].tolist() == [0.0] * 6


def test_top_associations_displays_the_table_rounded_to_3_decimals(capsys):
    polars_eda.top_associations(pl.DataFrame(ASSOCIATED), n=2)

    expected = pd.DataFrame({"column_a": ["a", "a"], "column_b": ["copy", "num"], "cramers_v": [1.0, 0.577]})
    assert capsys.readouterr().out.strip() == expected.to_string().strip()


# --- plot_association_heatmap -------------------------------------------------


@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("data", [pytest.param(ASSOCIATED, id="associated"), pytest.param(BUCKETED, id="bucketed")])
def test_plot_association_heatmap_draws_and_returns_nothing(data, cluster, shown_figures):
    assert polars_eda.plot_association_heatmap(pl.DataFrame(data), cluster=cluster) is None


@pytest.mark.parametrize("cluster", [True, False])
def test_plot_association_heatmap_draws_and_returns_nothing_on_the_demo_data(cluster, churn_pl, shown_figures):
    assert polars_eda.plot_association_heatmap(churn_pl, cluster=cluster) is None


@pytest.mark.parametrize("cluster", [True, False])
def test_plot_association_heatmap_draws_and_returns_nothing_on_people(cluster, shown_figures):
    assert polars_eda.plot_association_heatmap(pl.DataFrame(PEOPLE), cluster=cluster) is None


def test_plot_association_heatmap_shows_one_figure_and_closes_it(shown_figures):
    polars_eda.plot_association_heatmap(pl.DataFrame(ASSOCIATED))

    assert len(shown_figures) == 1
    # The heatmap, then its colour bar.
    assert shown_figures[0]["titles"][0] == "Association (Cramér's V)"
    assert plt.get_fignums() == []


def test_plot_association_heatmap_draws_each_pair_once_on_a_fixed_0_to_1_scale(shown_figures, shown_heatmap):
    polars_eda.plot_association_heatmap(pl.DataFrame(ASSOCIATED), cluster=False)

    order, values = shown_heatmap(shown_figures[0])
    # The values of top_associations: 1, sqrt(1/3) twice and 0 three times.
    assert order == ["a", "copy", "num", "constant"]
    assert values == ["0.00", "0.00", "0.00", "0.58", "0.58", "1.00"]
    assert shown_figures[0]["panels"][0].collections[0].get_clim() == (0, 1)


def test_plot_association_heatmap_puts_columns_that_go_together_side_by_side(shown_figures, shown_heatmap):
    polars_eda.plot_association_heatmap(pl.DataFrame(APART))

    order, _ = shown_heatmap(shown_figures[0])
    assert sorted(order) == ["a", "c", "unrelated"]
    assert abs(order.index("a") - order.index("c")) == 1


def test_plot_association_heatmap_without_cluster_keeps_dataset_order(shown_figures, shown_heatmap):
    polars_eda.plot_association_heatmap(pl.DataFrame(APART), cluster=False)

    order, _ = shown_heatmap(shown_figures[0])
    assert order == ["a", "unrelated", "c"]


def test_plot_association_heatmap_with_fewer_than_two_columns_prints_a_message(shown_figures, capsys):
    df = pl.DataFrame({"a": ["x", "y"], "when": [date(2024, 1, 1), date(2024, 2, 1)]})

    polars_eda.plot_association_heatmap(df)

    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    assert shown_figures == []
