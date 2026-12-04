"""Tests for plot_numeric_distributions and plot_categorical_distributions in polars_eda."""

import matplotlib.pyplot as plt
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda


def drawn_panels():
    """The visible panels (axes) of the current figure, in drawing order."""
    return [ax for ax in plt.gcf().axes if ax.get_visible()]


def panel_titles():
    return [ax.get_title() for ax in drawn_panels()]


def bars(panel):
    """Read a bar plot panel's (label, count) pairs, top to bottom."""
    labels = [label.get_text() for label in panel.get_yticklabels()]
    counts = [bar.get_width() for bar in panel.patches]
    return list(zip(labels, counts))


def test_plot_numeric_distributions_draws_one_panel_per_numeric_column(numbers_pl):
    result = polars_eda.plot_numeric_distributions(numbers_pl)

    assert result is None
    assert panel_titles() == ["visits", "price", "constant", "unrecorded (all missing)"]


def histogram(panel):
    """Read a histogram panel's bars as (left edge, width, height) triples."""
    return [(bar.get_x(), bar.get_width(), bar.get_height()) for bar in panel.patches]


def test_plot_numeric_distributions_samples_a_frame_larger_than_max_rows():
    df = pl.DataFrame({"x": [float(i) for i in range(1000)]})

    polars_eda.plot_numeric_distributions(df, max_rows=100)

    assert plt.gcf().get_suptitle() == "sample of 100 of 1,000 rows"
    assert sum(height for _, _, height in histogram(drawn_panels()[0])) == 100


def test_plot_numeric_distributions_plots_all_rows_up_to_max_rows(numbers_pl):
    polars_eda.plot_numeric_distributions(numbers_pl, columns=["visits"], max_rows=10)

    assert plt.gcf().get_suptitle() == ""
    assert sum(height for _, _, height in histogram(drawn_panels()[0])) == 10


def test_plot_numeric_distributions_draws_the_same_sample_every_run():
    df = pl.DataFrame({"x": [float(i) ** 2 for i in range(1000)]})

    polars_eda.plot_numeric_distributions(df, max_rows=50)
    first = histogram(drawn_panels()[0])
    plt.close("all")
    polars_eda.plot_numeric_distributions(df, max_rows=50)
    second = histogram(drawn_panels()[0])

    assert first == second


def test_plot_numeric_distributions_ignores_null_and_nan(numbers_pl):
    polars_eda.plot_numeric_distributions(numbers_pl, columns=["price"])

    assert panel_titles() == ["price"]
    assert sum(height for _, _, height in histogram(drawn_panels()[0])) == 8


def test_plot_numeric_distributions_lays_out_many_columns_in_a_grid(wide_pl):
    polars_eda.plot_numeric_distributions(wide_pl)

    assert panel_titles() == [f"x{i}" for i in range(12)]


def test_plot_numeric_distributions_names_an_unknown_column(numbers_pl):
    with pytest.raises(ValueError, match="'height'"):
        polars_eda.plot_numeric_distributions(numbers_pl, columns=["price", "height"])


def test_plot_numeric_distributions_names_a_column_that_is_not_numeric(numbers_pl):
    with pytest.raises(ValueError, match="'city' is not a numeric column"):
        polars_eda.plot_numeric_distributions(numbers_pl, columns=["city"])


def test_plot_numeric_distributions_with_no_numeric_columns_prints_and_draws_nothing(
    numbers_pl, capsys
):
    polars_eda.plot_numeric_distributions(numbers_pl.select("member", "joined", "city"))

    assert capsys.readouterr().out.strip() == "No numeric columns to plot."
    assert plt.get_fignums() == []


def test_plot_numeric_distributions_with_no_rows_prints_and_draws_nothing(numbers_pl, capsys):
    polars_eda.plot_numeric_distributions(numbers_pl.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []


def test_plot_categorical_distributions_draws_one_panel_per_categorical_column(passengers_pl):
    result = polars_eda.plot_categorical_distributions(passengers_pl)

    assert result is None
    assert panel_titles() == [
        "sex", "alone", "deck", "ticket", "country", "cabin (all missing)", "klass"
    ]


def test_plot_categorical_distributions_counts_non_missing_values_most_frequent_first(
    passengers_pl,
):
    polars_eda.plot_categorical_distributions(passengers_pl, columns=["deck"])

    assert bars(drawn_panels()[0]) == [("B", 4), ("C", 2), ("E", 1)]


def test_plot_categorical_distributions_cuts_a_high_cardinality_column_to_top_n(passengers_pl):
    polars_eda.plot_categorical_distributions(passengers_pl, columns=["ticket"], top_n=3)

    # Ten tickets seen once each: the tie goes to the three that sort first.
    assert bars(drawn_panels()[0]) == [("A1", 1), ("A10", 1), ("A2", 1)]


def test_plot_categorical_distributions_draws_boolean_and_category_columns(passengers_pl):
    polars_eda.plot_categorical_distributions(passengers_pl, columns=["alone", "klass"])

    alone, klass = drawn_panels()
    assert bars(alone) == [("True", 6), ("False", 4)]
    assert bars(klass) == [("Third", 5), ("First", 3), ("Second", 2)]


def test_plot_categorical_distributions_tie_ignores_the_declared_category_order(shirts_pl):
    polars_eda.plot_categorical_distributions(shirts_pl, top_n=1)

    assert bars(drawn_panels()[0]) == [("large", 3)]


def test_plot_categorical_distributions_counts_all_rows_of_a_large_frame():
    # 150,000 rows, more than the histograms' default max_rows: counts are exact.
    df = pl.DataFrame({"size": ["small"] * 90_000 + ["large"] * 60_000})

    polars_eda.plot_categorical_distributions(df)

    assert bars(drawn_panels()[0]) == [("small", 90_000), ("large", 60_000)]
    assert plt.gcf().get_suptitle() == ""


def test_plot_categorical_distributions_on_a_single_row(passengers_pl):
    polars_eda.plot_categorical_distributions(passengers_pl.head(1), columns=["sex"])

    assert bars(drawn_panels()[0]) == [("male", 1)]


def test_plot_categorical_distributions_names_an_unknown_column(passengers_pl):
    with pytest.raises(ValueError, match="'colour'"):
        polars_eda.plot_categorical_distributions(passengers_pl, columns=["colour"])


def test_plot_categorical_distributions_names_a_column_that_is_not_categorical(passengers_pl):
    with pytest.raises(ValueError, match="'fare' is not a categorical column"):
        polars_eda.plot_categorical_distributions(passengers_pl, columns=["sex", "fare"])


def test_plot_categorical_distributions_with_no_categorical_columns_prints_and_draws_nothing(
    passengers_pl, capsys
):
    polars_eda.plot_categorical_distributions(passengers_pl.select("age", "fare", "boarded"))

    assert capsys.readouterr().out.strip() == "No categorical columns to plot."
    assert plt.get_fignums() == []


def test_plot_categorical_distributions_with_no_rows_prints_and_draws_nothing(
    passengers_pl, capsys
):
    polars_eda.plot_categorical_distributions(passengers_pl.head(0))

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert plt.get_fignums() == []
