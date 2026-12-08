"""Tests for plot_numeric_distributions and plot_categorical_distributions in pandas_eda."""

import matplotlib.pyplot as plt
import pytest

from at_ds_toolkit.eda import pandas_eda


def test_plot_numeric_distributions_shows_one_figure_per_numeric_column(numbers_pd, shown_figures):
    result = pandas_eda.plot_numeric_distributions(numbers_pd)

    assert result is None
    assert [figure["titles"] for figure in shown_figures] == [
        ["visits"],
        ["price"],
        ["constant"],
        ["unrecorded (all missing)"],
    ]
    assert plt.get_fignums() == []


def test_plot_numeric_distributions_restricts_to_named_columns(numbers_pd, shown_figures):
    pandas_eda.plot_numeric_distributions(numbers_pd, columns=["price"])

    assert [figure["titles"] for figure in shown_figures] == [["price"]]


def test_plot_numeric_distributions_shows_many_columns_in_column_order(wide_pd, shown_figures):
    pandas_eda.plot_numeric_distributions(wide_pd)

    assert [figure["titles"] for figure in shown_figures] == [[f"x{i}"] for i in range(12)]
    assert plt.get_fignums() == []


def test_plot_numeric_distributions_draws_8_by_4_inch_figures(numbers_pd, shown_figures):
    pandas_eda.plot_numeric_distributions(numbers_pd, columns=["visits", "unrecorded"])

    assert [figure["size"] for figure in shown_figures] == [(8.0, 4.0), (8.0, 4.0)]


def test_plot_numeric_distributions_names_an_unknown_column(numbers_pd):
    with pytest.raises(ValueError, match="'height'"):
        pandas_eda.plot_numeric_distributions(numbers_pd, columns=["price", "height"])


def test_plot_numeric_distributions_names_a_column_that_is_not_numeric(numbers_pd):
    with pytest.raises(ValueError, match="'city' is not a numeric column"):
        pandas_eda.plot_numeric_distributions(numbers_pd, columns=["city"])


def test_plot_numeric_distributions_with_no_numeric_columns_prints_and_draws_nothing(numbers_pd, capsys, shown_figures):
    pandas_eda.plot_numeric_distributions(numbers_pd[["member", "joined", "city"]])

    assert capsys.readouterr().out.strip() == "No numeric columns to plot."
    assert plt.get_fignums() == []
    assert shown_figures == []


def test_plot_numeric_distributions_with_no_rows_prints_and_draws_nothing(numbers_pd, capsys, shown_figures):
    pandas_eda.plot_numeric_distributions(numbers_pd.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []
    assert shown_figures == []


def bars(figure):
    """Read a shown bar plot figure's (label, count) pairs, top to bottom."""
    counts = [bar.get_width() for bar in figure["panels"][0].patches]
    return list(zip(figure["yticklabels"], counts))


def test_plot_categorical_distributions_shows_one_figure_per_categorical_column(passengers_pd, shown_figures):
    result = pandas_eda.plot_categorical_distributions(passengers_pd)

    assert result is None
    assert [figure["titles"] for figure in shown_figures] == [
        ["sex"],
        ["alone"],
        ["deck"],
        ["ticket"],
        ["country"],
        ["cabin (all missing)"],
        ["klass"],
    ]
    assert plt.get_fignums() == []


def test_plot_categorical_distributions_grows_a_figure_with_its_number_of_bars(passengers_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["deck", "ticket", "cabin"])

    # 8 inches wide; max(3, 0.35 x bars) tall: deck 3 bars, ticket 10, cabin none.
    assert [figure["size"] for figure in shown_figures] == [(8.0, 3.0), (8.0, pytest.approx(3.5)), (8.0, 3.0)]


def test_plot_categorical_distributions_cuts_labels_over_30_characters(jobs_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(jobs_pd)

    assert bars(shown_figures[0]) == [
        ("Senior Vice President of Glob…", 4),
        ("Senior Vice President of Glob…", 3),
        ("Thirty-one characters long, y…", 2),
        ("Exactly thirty characters long", 1),
    ]


def test_plot_categorical_distributions_counts_non_missing_values_most_frequent_first(passengers_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["deck"])

    assert bars(shown_figures[0]) == [("B", 4), ("C", 2), ("E", 1)]


def test_plot_categorical_distributions_cuts_a_high_cardinality_column_to_top_n(passengers_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["ticket"], top_n=3)

    # Ten tickets seen once each: the tie goes to the three that sort first.
    assert bars(shown_figures[0]) == [("A1", 1), ("A10", 1), ("A2", 1)]


def test_plot_categorical_distributions_draws_boolean_and_category_columns(passengers_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd, columns=["alone", "klass"])

    alone, klass = shown_figures
    assert bars(alone) == [("True", 6), ("False", 4)]
    assert bars(klass) == [("Third", 5), ("First", 3), ("Second", 2)]


def test_plot_categorical_distributions_tie_ignores_the_declared_category_order(shirts_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(shirts_pd, top_n=1)

    assert bars(shown_figures[0]) == [("large", 3)]


def test_plot_categorical_distributions_on_a_single_row(passengers_pd, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd.head(1), columns=["sex"])

    assert bars(shown_figures[0]) == [("male", 1)]


def test_plot_categorical_distributions_names_an_unknown_column(passengers_pd):
    with pytest.raises(ValueError, match="'colour'"):
        pandas_eda.plot_categorical_distributions(passengers_pd, columns=["colour"])


def test_plot_categorical_distributions_names_a_column_that_is_not_categorical(passengers_pd):
    with pytest.raises(ValueError, match="'fare' is not a categorical column"):
        pandas_eda.plot_categorical_distributions(passengers_pd, columns=["sex", "fare"])


def test_plot_categorical_distributions_with_no_categorical_columns_prints_and_draws_nothing(
    passengers_pd, capsys, shown_figures
):
    pandas_eda.plot_categorical_distributions(passengers_pd[["age", "fare", "boarded"]])

    assert capsys.readouterr().out.strip() == "No categorical columns to plot."
    assert plt.get_fignums() == []
    assert shown_figures == []


def test_plot_categorical_distributions_with_no_rows_prints_and_draws_nothing(passengers_pd, capsys, shown_figures):
    pandas_eda.plot_categorical_distributions(passengers_pd.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []
    assert shown_figures == []
