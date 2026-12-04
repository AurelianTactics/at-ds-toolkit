"""Tests for plot_numeric_distributions and plot_categorical_distributions in pandas_eda."""

import matplotlib.pyplot as plt
import pytest

from at_ds_toolkit.eda import pandas_eda


def drawn_panels():
    """The visible panels (axes) of the current figure, in drawing order."""
    return [ax for ax in plt.gcf().axes if ax.get_visible()]


def panel_titles():
    return [ax.get_title() for ax in drawn_panels()]


def test_plot_numeric_distributions_draws_one_panel_per_numeric_column(numbers_pd):
    result = pandas_eda.plot_numeric_distributions(numbers_pd)

    assert result is None
    assert panel_titles() == ["visits", "price", "constant", "unrecorded (all missing)"]


def test_plot_numeric_distributions_restricts_to_named_columns(numbers_pd):
    pandas_eda.plot_numeric_distributions(numbers_pd, columns=["price"])

    assert panel_titles() == ["price"]


def test_plot_numeric_distributions_lays_out_many_columns_in_a_grid(wide_pd):
    pandas_eda.plot_numeric_distributions(wide_pd)

    assert panel_titles() == [f"x{i}" for i in range(12)]


def test_plot_numeric_distributions_names_an_unknown_column(numbers_pd):
    with pytest.raises(ValueError, match="'height'"):
        pandas_eda.plot_numeric_distributions(numbers_pd, columns=["price", "height"])


def test_plot_numeric_distributions_names_a_column_that_is_not_numeric(numbers_pd):
    with pytest.raises(ValueError, match="'city' is not a numeric column"):
        pandas_eda.plot_numeric_distributions(numbers_pd, columns=["city"])


def test_plot_numeric_distributions_with_no_numeric_columns_prints_and_draws_nothing(
    numbers_pd, capsys
):
    pandas_eda.plot_numeric_distributions(numbers_pd[["member", "joined", "city"]])

    assert capsys.readouterr().out.strip() == "No numeric columns to plot."
    assert plt.get_fignums() == []


def test_plot_numeric_distributions_with_no_rows_prints_and_draws_nothing(numbers_pd, capsys):
    pandas_eda.plot_numeric_distributions(numbers_pd.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []


def bars(panel):
    """Read a bar plot panel's (label, count) pairs, top to bottom."""
    labels = [label.get_text() for label in panel.get_yticklabels()]
    counts = [bar.get_width() for bar in panel.patches]
    return list(zip(labels, counts))


def test_plot_categorical_distributions_draws_one_panel_per_categorical_column(passengers_pd):
    result = pandas_eda.plot_categorical_distributions(passengers_pd)

    assert result is None
    assert panel_titles() == [
        "sex", "alone", "deck", "ticket", "country", "cabin (all missing)", "klass"
    ]


def test_plot_categorical_distributions_counts_non_missing_values_most_frequent_first(
    passengers_pd,
):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["deck"])

    assert bars(drawn_panels()[0]) == [("B", 4), ("C", 2), ("E", 1)]


def test_plot_categorical_distributions_cuts_a_high_cardinality_column_to_top_n(passengers_pd):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["ticket"], top_n=3)

    # Ten tickets seen once each: the tie goes to the three that sort first.
    assert bars(drawn_panels()[0]) == [("A1", 1), ("A10", 1), ("A2", 1)]


def test_plot_categorical_distributions_draws_boolean_and_category_columns(passengers_pd):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["alone", "klass"])

    alone, klass = drawn_panels()
    assert bars(alone) == [("True", 6), ("False", 4)]
    assert bars(klass) == [("Third", 5), ("First", 3), ("Second", 2)]


def test_plot_categorical_distributions_tie_ignores_the_declared_category_order(shirts_pd):
    pandas_eda.plot_categorical_distributions(shirts_pd, top_n=1)

    assert bars(drawn_panels()[0]) == [("large", 3)]


def test_plot_categorical_distributions_on_a_single_row(passengers_pd):
    pandas_eda.plot_categorical_distributions(passengers_pd.head(1), columns=["sex"])

    assert bars(drawn_panels()[0]) == [("male", 1)]


def test_plot_categorical_distributions_names_an_unknown_column(passengers_pd):
    with pytest.raises(ValueError, match="'colour'"):
        pandas_eda.plot_categorical_distributions(passengers_pd, columns=["colour"])


def test_plot_categorical_distributions_names_a_column_that_is_not_categorical(passengers_pd):
    with pytest.raises(ValueError, match="'fare' is not a categorical column"):
        pandas_eda.plot_categorical_distributions(passengers_pd, columns=["sex", "fare"])


def test_plot_categorical_distributions_with_no_categorical_columns_prints_and_draws_nothing(
    passengers_pd, capsys
):
    pandas_eda.plot_categorical_distributions(passengers_pd[["age", "fare", "boarded"]])

    assert capsys.readouterr().out.strip() == "No categorical columns to plot."
    assert plt.get_fignums() == []


def test_plot_categorical_distributions_with_no_rows_prints_and_draws_nothing(
    passengers_pd, capsys
):
    pandas_eda.plot_categorical_distributions(passengers_pd.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []
