"""Tests for at_ds_toolkit.eda.pandas_eda."""

import re

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda


def non_missing_count(out, column):
    """Read a column's non-missing count from pandas' info() output."""
    match = re.search(rf"\b{column}\s+(\d+) non-null", out)
    return int(match.group(1))


def test_overview_counts_three_identical_rows_as_two_duplicates(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "Duplicate rows: 2" in out


def test_overview_states_size_dtypes_non_missing_counts_and_memory(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert "10 entries" in out
    assert "total 5 columns" in out
    assert re.search(r"\bfare\s+8 non-null\s+float64", out)
    assert non_missing_count(out, "name") == 10
    assert non_missing_count(out, "age") == 9
    assert non_missing_count(out, "survived") == 10
    assert "memory usage" in out


def test_overview_counts_all_missing_column_as_zero_non_missing(people_pd, capsys):
    pandas_eda.overview(people_pd)

    out = capsys.readouterr().out
    assert non_missing_count(out, "notes") == 0


def test_overview_returns_nothing(people_pd):
    assert pandas_eda.overview(people_pd) is None


def test_overview_on_empty_dataframe(empty_pd, capsys):
    pandas_eda.overview(empty_pd)

    out = capsys.readouterr().out
    assert "0 entries" in out
    assert "total 5 columns" in out
    assert "Duplicate rows: 0" in out


def test_overview_on_single_row(single_row_pd, capsys):
    pandas_eda.overview(single_row_pd)

    out = capsys.readouterr().out
    assert "1 entries" in out
    assert non_missing_count(out, "age") == 1
    assert "Duplicate rows: 0" in out


# --- missing_summary ---------------------------------------------------------


def missing_table(rows):
    """Build an expected missing summary from (column, n_missing, pct_missing) rows."""
    return pd.DataFrame(
        {
            "n_missing": pd.Series([n for _, n, _ in rows], dtype="int64"),
            "pct_missing": pd.Series([pct for _, _, pct in rows], dtype="float64"),
        }
    ).set_axis(pd.Index([name for name, _, _ in rows], dtype="str"))


def test_missing_summary_lists_columns_with_missing_values_worst_first(people_pd):
    summary = pandas_eda.missing_summary(people_pd)

    expected = missing_table([("notes", 10, 100.0), ("fare", 2, 20.0), ("age", 1, 10.0)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_displays_the_table_it_returns(people_pd, capsys):
    summary = pandas_eda.missing_summary(people_pd)

    out = capsys.readouterr().out
    assert out.strip() == summary.to_string().strip()


def test_missing_summary_counts_sentinels_of_mixed_types(sentinels_pd):
    summary = pandas_eda.missing_summary(sentinels_pd, na_values=[-999, ""])

    expected = missing_table(
        [("score", 3, 50.0), ("code", 2, 200 / 6), ("label", 2, 200 / 6)]
    )
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_without_na_values_ignores_sentinels(sentinels_pd):
    summary = pandas_eda.missing_summary(sentinels_pd)

    expected = missing_table([("score", 2, 200 / 6), ("label", 1, 100 / 6)])
    pd.testing.assert_frame_equal(summary, expected)


def test_missing_summary_does_not_modify_the_input(sentinels_pd):
    before = sentinels_pd.copy()

    pandas_eda.missing_summary(sentinels_pd)
    pandas_eda.missing_summary(sentinels_pd, na_values=[-999, ""])

    pd.testing.assert_frame_equal(sentinels_pd, before)


def test_missing_summary_with_nothing_missing_is_empty(people_pd):
    summary = pandas_eda.missing_summary(people_pd[["name", "survived"]])

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]


def test_missing_summary_on_empty_dataframe_is_empty(empty_pd):
    summary = pandas_eda.missing_summary(empty_pd)

    assert summary.empty
    assert list(summary.columns) == ["n_missing", "pct_missing"]

# --- categorical_summary ---


def categorical_row(summary, column):
    """Read one column's (n_unique, top, top_pct) from the categorical summary."""
    row = summary.loc[column]
    return row["n_unique"], row["top"], row["top_pct"]


def test_categorical_summary_tie_goes_to_value_that_sorts_first(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "sex") == (2, "female", 50.0)


def test_categorical_summary_includes_boolean_column(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "alone") == (2, True, 60.0)


def test_categorical_summary_top_pct_is_share_of_all_rows_with_some_missing(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "deck") == (3, "B", 40.0)


def test_categorical_summary_column_with_every_value_unique(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "ticket") == (10, "A1", 10.0)


def test_categorical_summary_column_with_single_distinct_value(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "country") == (1, "UK", 100.0)


def test_categorical_summary_includes_category_column(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert categorical_row(summary, "klass") == (3, "Third", 50.0)


def test_categorical_summary_all_missing_column_has_no_top(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    n_unique, top, top_pct = categorical_row(summary, "cabin")
    assert n_unique == 0
    assert pd.isna(top)
    assert pd.isna(top_pct)


def test_categorical_summary_has_one_row_per_categorical_column_only(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd)

    assert list(summary.index) == ["sex", "alone", "deck", "ticket", "country", "cabin", "klass"]
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_categorical_columns_is_empty(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd[["age", "fare", "boarded"]])

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_with_no_rows_is_empty(passengers_pd):
    summary = pandas_eda.categorical_summary(passengers_pd.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == ["n_unique", "top", "top_pct"]


def test_categorical_summary_displays_the_table_it_returns(passengers_pd, capsys):
    summary = pandas_eda.categorical_summary(passengers_pd)

    out = capsys.readouterr().out
    assert isinstance(summary, pd.DataFrame)
    assert "top_pct" in out
    assert "female" in out


# --- numeric_summary -------------------------------------------------------


def test_numeric_summary_gives_describe_statistics_zeros_and_unique_counts(
    numbers_pd, numbers_summary
):
    summary = pandas_eda.numeric_summary(numbers_pd)

    pd.testing.assert_frame_equal(summary, numbers_summary, check_dtype=False)


def test_numeric_summary_ignores_boolean_datetime_and_string_columns(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd)

    assert list(summary.index) == ["visits", "price", "constant", "unrecorded"]


def test_numeric_summary_shows_only_the_requested_percentiles(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd, percentiles=[0.01, 0.99])

    assert list(summary.columns) == [
        "count", "mean", "std", "min", "1%", "99%", "max", "n_zeros", "n_unique"
    ]
    # visits sorted 0 0 0 1 2 3 4 5 6 9: 99% at position 8.91 -> 6 + 0.91 * 3.
    assert summary.loc["visits", "1%"] == pytest.approx(0.0)
    assert summary.loc["visits", "99%"] == pytest.approx(8.73)
    # price sorted 0 0 1.5 2.5 2.5 4.5 6.5 8.5: 99% at 6.93 -> 6.5 + 0.93 * 2.
    assert summary.loc["price", "99%"] == pytest.approx(8.36)


def test_numeric_summary_with_no_numeric_columns_is_empty(numbers_pd, numbers_summary):
    summary = pandas_eda.numeric_summary(numbers_pd[["member", "joined", "city"]])

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_with_no_rows_is_empty(numbers_pd, numbers_summary):
    summary = pandas_eda.numeric_summary(numbers_pd.head(0))

    assert len(summary) == 0
    assert list(summary.columns) == list(numbers_summary.columns)


def test_numeric_summary_on_single_row(numbers_pd):
    summary = pandas_eda.numeric_summary(numbers_pd.head(1))

    nan = float("nan")
    expected = pd.DataFrame.from_dict(
        {
            "visits": [1, 0, nan, 0, 0, 0, 0, 0, 1, 1],
            "price": [1, 1.5, nan, 1.5, 1.5, 1.5, 1.5, 1.5, 0, 1],
            "constant": [1, 7, nan, 7, 7, 7, 7, 7, 0, 1],
            "unrecorded": [0, nan, nan, nan, nan, nan, nan, nan, 0, 0],
        },
        orient="index",
        columns=["count", "mean", "std", "min", "25%", "50%", "75%", "max", "n_zeros", "n_unique"],
    )
    pd.testing.assert_frame_equal(summary, expected, check_dtype=False)


def test_numeric_summary_displays_the_table(numbers_pd, capsys):
    pandas_eda.numeric_summary(numbers_pd)

    out = capsys.readouterr().out
    assert "n_unique" in out
    assert "visits" in out


# --- plot_numeric_distributions and plot_categorical_distributions ----------

import matplotlib.pyplot as plt  # noqa: E402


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
    """Read a bar chart panel's (label, count) pairs, top to bottom."""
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
