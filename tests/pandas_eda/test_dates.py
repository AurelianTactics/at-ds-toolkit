"""Tests for plot_counts_over_time in pandas_eda."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda


def test_plot_counts_over_time_counts_rows_per_month_by_default(signups_pd, counts_by_period, shown_figures):
    table = pandas_eda.plot_counts_over_time(signups_pd, "signed_up")

    pd.testing.assert_frame_equal(table, counts_by_period["month"])


@pytest.mark.parametrize("period", ["week", "month", "quarter", "year"])
def test_plot_counts_over_time_labels_each_period_by_its_first_day(
    signups_pd, counts_by_period, period, shown_figures
):
    # Weeks start on Monday: Sunday 2024-01-07 is in the week of 2024-01-01.
    table = pandas_eda.plot_counts_over_time(signups_pd, "signed_up", period=period)

    pd.testing.assert_frame_equal(table, counts_by_period[period])


def test_plot_counts_over_time_counts_days_with_none_as_0(
    signups_pd, signups_by_day_first_four, shown_figures
):
    table = pandas_eda.plot_counts_over_time(signups_pd.head(4), "signed_up", period="day")

    pd.testing.assert_frame_equal(table, signups_by_day_first_four)


def test_plot_counts_over_time_takes_a_column_with_times_of_day(
    signup_times_pd, counts_by_period, shown_figures
):
    # Late on Sunday 2024-01-07 is still in the week of Monday 2024-01-01.
    table = pandas_eda.plot_counts_over_time(signup_times_pd, "signed_up", period="week")

    pd.testing.assert_frame_equal(table, counts_by_period["week"])


def test_plot_counts_over_time_prints_how_many_rows_have_no_date(signups_pd, capsys, shown_figures):
    pandas_eda.plot_counts_over_time(signups_pd, "signed_up")

    assert capsys.readouterr().out.strip() == "1 of 8 rows have a missing signed_up and are left out."


def test_plot_counts_over_time_prints_nothing_when_every_row_has_a_date(signups_pd, capsys, shown_figures):
    pandas_eda.plot_counts_over_time(signups_pd.head(4), "signed_up")

    assert capsys.readouterr().out == ""


def test_plot_counts_over_time_splits_by_segment_with_other_and_missing(
    signups_pd, signups_by_month_and_plan, shown_figures
):
    table = pandas_eda.plot_counts_over_time(signups_pd, "signed_up", segment="plan", n_segments=1)

    pd.testing.assert_frame_equal(table, signups_by_month_and_plan)


def test_plot_counts_over_time_tells_to_parse_a_column_of_text_first(signup_text_pd):
    with pytest.raises(ValueError, match="'signed_up' is not a date column; parse it into dates first"):
        pandas_eda.plot_counts_over_time(signup_text_pd, "signed_up")


def test_plot_counts_over_time_names_an_unknown_column(signups_pd):
    with pytest.raises(ValueError, match="'joined'"):
        pandas_eda.plot_counts_over_time(signups_pd, "joined")


def test_plot_counts_over_time_names_an_unknown_period(signups_pd):
    with pytest.raises(ValueError, match="'hour'"):
        pandas_eda.plot_counts_over_time(signups_pd, "signed_up", period="hour")


@pytest.mark.parametrize("segment", ["signed_up", "renewed"])
def test_plot_counts_over_time_will_not_split_by_a_date_column(signups_pd, segment):
    with pytest.raises(ValueError, match=f"'{segment}' is not a categorical or numeric column"):
        pandas_eda.plot_counts_over_time(signups_pd, "signed_up", segment=segment)


def test_plot_counts_over_time_shows_one_figure_titled_with_the_column_and_period(signups_pd, shown_figures):
    pandas_eda.plot_counts_over_time(signups_pd, "signed_up", period="week")

    assert [figure["titles"] for figure in shown_figures] == [["signed_up by week"]]
    assert plt.get_fignums() == []


def test_plot_counts_over_time_draws_one_line_per_segment_with_a_legend(signups_pd, shown_figures):
    pandas_eda.plot_counts_over_time(signups_pd, "signed_up", segment="plan", n_segments=1)

    (panel,) = shown_figures[0]["panels"]
    assert [line.get_label() for line in panel.get_lines()] == ["basic", "(other)", "(missing)"]
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ["basic", "(other)", "(missing)"]


def test_plot_counts_over_time_does_not_display_the_table(signups_pd, capsys, shown_figures):
    pandas_eda.plot_counts_over_time(signups_pd.head(4), "signed_up")

    assert capsys.readouterr().out == ""


def test_plot_counts_over_time_with_no_rows_prints_and_draws_nothing(
    signups_pd, no_rows_counts_table, capsys, shown_figures
):
    table = pandas_eda.plot_counts_over_time(signups_pd.head(0), "signed_up")

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert shown_figures == []
    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(table, no_rows_counts_table)


def test_plot_counts_over_time_with_no_dates_prints_and_draws_nothing(
    no_signups_pd, no_rows_counts_table, capsys, shown_figures
):
    table = pandas_eda.plot_counts_over_time(no_signups_pd, "signed_up")

    assert capsys.readouterr().out.splitlines() == [
        "3 of 3 rows have a missing signed_up and are left out.",
        "No rows to plot.",
    ]
    assert shown_figures == []
    pd.testing.assert_frame_equal(table, no_rows_counts_table)


def test_plot_counts_over_time_with_no_dates_and_a_segment_returns_a_table_with_no_columns(
    no_signups_pd, shown_figures
):
    table = pandas_eda.plot_counts_over_time(no_signups_pd, "signed_up", segment="plan")

    assert table.empty
    assert list(table.columns) == []
    assert table.index.name == "period"
    assert shown_figures == []


def test_plot_counts_over_time_names_an_unknown_segment(signups_pd):
    with pytest.raises(ValueError, match="'tier'"):
        pandas_eda.plot_counts_over_time(signups_pd, "signed_up", segment="tier")
