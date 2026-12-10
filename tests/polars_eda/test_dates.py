"""Tests for plot_counts_over_time in polars_eda."""

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import polars_eda

from data.dates import (
    NO_DATES,
    SIGNUP_TEXT,
    SIGNUP_TIMES,
    TICKS,
    UPDATE_TIMES,
    calendar_table,
    churn_words,
    churns,
    churns_by_day_first_four,
    churns_first_three_by_month,
    counts_by_period,
    joined_calendar_rows,
    no_date_summary,
    no_dates_days_between,
    no_rates_table,
    no_rows_table,
    no_signups,
    rates_by_period,
    shop_visits,
    shop_visits_calendar,
    signups,
    signups_by_day_first_four,
    signups_by_month_and_plan,
    ticks_date_summary,
    update_times_days_between,
    updates,
    updates_days_between,
    visited_calendar_rows,
    visits,
    visits_date_summary,
    zoned_orders,
    zoned_orders_date_summary,
)


@pytest.mark.parametrize("period", ["week", "month", "quarter", "year"])
def test_plot_counts_over_time_labels_each_period_by_its_first_day(period, shown_figures):
    # Weeks start on Monday: Sunday 2024-01-07 is in the week of 2024-01-01.
    table = polars_eda.plot_counts_over_time(signups("polars"), "signed_up", period=period)

    pd.testing.assert_frame_equal(table, counts_by_period()[period])


def test_plot_counts_over_time_counts_rows_per_month_by_default(shown_figures):
    table = polars_eda.plot_counts_over_time(signups("polars"), "signed_up")

    pd.testing.assert_frame_equal(table, counts_by_period()["month"])


def test_plot_counts_over_time_counts_days_with_none_as_0(shown_figures):
    table = polars_eda.plot_counts_over_time(signups("polars").head(4), "signed_up", period="day")

    pd.testing.assert_frame_equal(table, signups_by_day_first_four())


def test_plot_counts_over_time_takes_a_column_with_times_of_day(shown_figures):
    # Late on Sunday 2024-01-07 is still in the week of Monday 2024-01-01.
    table = polars_eda.plot_counts_over_time(pl.DataFrame(SIGNUP_TIMES), "signed_up", period="week")

    pd.testing.assert_frame_equal(table, counts_by_period()["week"])


def test_plot_counts_over_time_prints_how_many_rows_have_no_date(capsys, shown_figures):
    polars_eda.plot_counts_over_time(signups("polars"), "signed_up")

    assert capsys.readouterr().out.strip() == "1 of 8 rows have a missing signed_up and are left out."


def test_plot_counts_over_time_prints_nothing_when_every_row_has_a_date(capsys, shown_figures):
    polars_eda.plot_counts_over_time(signups("polars").head(4), "signed_up")

    assert capsys.readouterr().out == ""


def test_plot_counts_over_time_splits_by_segment_with_other_and_missing(shown_figures):
    table = polars_eda.plot_counts_over_time(signups("polars"), "signed_up", segment="plan", n_segments=1)

    pd.testing.assert_frame_equal(table, signups_by_month_and_plan())


def test_plot_counts_over_time_tells_to_parse_a_column_of_text_first():
    with pytest.raises(ValueError, match="'signed_up' is not a date column; parse it into dates first"):
        polars_eda.plot_counts_over_time(pl.DataFrame(SIGNUP_TEXT), "signed_up")


def test_plot_counts_over_time_names_an_unknown_column():
    with pytest.raises(ValueError, match="'joined'"):
        polars_eda.plot_counts_over_time(signups("polars"), "joined")


def test_plot_counts_over_time_names_an_unknown_period():
    with pytest.raises(ValueError, match="'hour'"):
        polars_eda.plot_counts_over_time(signups("polars"), "signed_up", period="hour")


@pytest.mark.parametrize("segment", ["signed_up", "renewed"])
def test_plot_counts_over_time_will_not_split_by_a_date_column(segment):
    with pytest.raises(ValueError, match=f"'{segment}' is not a categorical or numeric column"):
        polars_eda.plot_counts_over_time(signups("polars"), "signed_up", segment=segment)


def test_plot_counts_over_time_shows_one_figure_titled_with_the_column_and_period(shown_figures):
    polars_eda.plot_counts_over_time(signups("polars"), "signed_up", period="week")

    assert [figure["titles"] for figure in shown_figures] == [["signed_up by week"]]
    assert plt.get_fignums() == []


def test_plot_counts_over_time_draws_one_line_per_segment_with_a_legend(shown_figures):
    polars_eda.plot_counts_over_time(signups("polars"), "signed_up", segment="plan", n_segments=1)

    (panel,) = shown_figures[0]["panels"]
    assert [line.get_label() for line in panel.get_lines()] == ["basic", "(other)", "(missing)"]
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ["basic", "(other)", "(missing)"]


def test_plot_counts_over_time_does_not_display_the_table(capsys, shown_figures):
    polars_eda.plot_counts_over_time(signups("polars").head(4), "signed_up")

    assert capsys.readouterr().out == ""


def test_plot_counts_over_time_with_no_rows_prints_and_draws_nothing(capsys, shown_figures):
    table = polars_eda.plot_counts_over_time(signups("polars").head(0), "signed_up")

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert shown_figures == []
    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(table, no_rows_table())


def test_plot_counts_over_time_with_no_dates_prints_and_draws_nothing(capsys, shown_figures):
    table = polars_eda.plot_counts_over_time(no_signups("polars"), "signed_up")

    assert capsys.readouterr().out.splitlines() == [
        "3 of 3 rows have a missing signed_up and are left out.",
        "No rows to plot.",
    ]
    assert shown_figures == []
    pd.testing.assert_frame_equal(table, no_rows_table())


def test_plot_counts_over_time_with_no_dates_and_a_segment_returns_a_table_with_no_columns(shown_figures):
    table = polars_eda.plot_counts_over_time(no_signups("polars"), "signed_up", segment="plan")

    assert table.empty
    assert list(table.columns) == []
    assert table.index.name == "period"
    assert shown_figures == []


def test_plot_counts_over_time_names_an_unknown_segment():
    with pytest.raises(ValueError, match="'tier'"):
        polars_eda.plot_counts_over_time(signups("polars"), "signed_up", segment="tier")


# --- plot_target_rate_over_time ----------------------------------------------


def test_plot_target_rate_over_time_gives_each_months_rows_and_target_rate(shown_figures):
    # February has no rows: n 0 and a missing target rate, not a rate of 0.
    table = polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "signed_up")

    pd.testing.assert_frame_equal(table, rates_by_period()["month"])


@pytest.mark.parametrize("period", ["week", "month", "quarter", "year"])
def test_plot_target_rate_over_time_labels_each_period_by_its_first_day(period, shown_figures):
    # Weeks start on Monday: Sunday 2024-01-07 is in the week of 2024-01-01.
    table = polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "signed_up", period=period)

    pd.testing.assert_frame_equal(table, rates_by_period()[period])


def test_plot_target_rate_over_time_gives_days_with_no_rows_a_missing_target_rate(shown_figures):
    table = polars_eda.plot_target_rate_over_time(churns("polars").head(4), "churned", "signed_up", period="day")

    pd.testing.assert_frame_equal(table, churns_by_day_first_four())


def test_plot_target_rate_over_time_with_a_single_period(shown_figures):
    table = polars_eda.plot_target_rate_over_time(churns("polars").head(3), "churned", "signed_up")

    pd.testing.assert_frame_equal(table, churns_first_three_by_month())


def test_plot_target_rate_over_time_prints_how_many_rows_have_no_date_and_no_target(capsys, shown_figures):
    polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "signed_up")

    assert capsys.readouterr().out.splitlines() == [
        "1 of 9 rows have a missing signed_up and are left out.",
        "2 of 9 rows have a missing churned and are left out.",
    ]


def test_plot_target_rate_over_time_prints_nothing_when_every_row_has_a_date_and_a_target(capsys, shown_figures):
    polars_eda.plot_target_rate_over_time(churns("polars").head(4), "churned", "signed_up")

    assert capsys.readouterr().out == ""


def test_plot_target_rate_over_time_shows_one_figure_of_two_panels_sharing_the_time_axis(shown_figures):
    polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "signed_up")

    (figure,) = shown_figures
    assert figure["titles"] == ["churned rate by month of signed_up", ""]
    rate_panel, rows_panel = figure["panels"]
    assert rate_panel.get_shared_x_axes().joined(rate_panel, rows_panel)
    assert len(rows_panel.patches) == 4  # one bar per month, February's of height 0
    assert plt.get_fignums() == []


def test_plot_target_rate_over_time_names_a_target_that_is_not_binary():
    with pytest.raises(ValueError, match="Target 'churned' must hold only 0/1 integers or True/False"):
        polars_eda.plot_target_rate_over_time(churn_words("polars"), "churned", "signed_up")


def test_plot_target_rate_over_time_names_an_unknown_target():
    with pytest.raises(ValueError, match="'left'"):
        polars_eda.plot_target_rate_over_time(churns("polars"), "left", "signed_up")


def test_plot_target_rate_over_time_names_an_unknown_column():
    with pytest.raises(ValueError, match="'joined'"):
        polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "joined")


def test_plot_target_rate_over_time_tells_to_parse_a_column_that_is_not_dates_first():
    with pytest.raises(ValueError, match="'plan' is not a date column; parse it into dates first"):
        polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "plan")


def test_plot_target_rate_over_time_names_an_unknown_period():
    with pytest.raises(ValueError, match="'hour'"):
        polars_eda.plot_target_rate_over_time(churns("polars"), "churned", "signed_up", period="hour")


def test_plot_target_rate_over_time_with_no_rows_prints_and_draws_nothing(capsys, shown_figures):
    table = polars_eda.plot_target_rate_over_time(churns("polars").head(0), "churned", "signed_up")

    assert capsys.readouterr().out.strip() == "No rows to plot."
    assert shown_figures == []
    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(table, no_rates_table())


def test_plot_target_rate_over_time_with_no_target_where_there_is_a_date_draws_nothing(capsys, shown_figures):
    # Row 4 has a target but no date; rows 5 and 8 a date but no target.
    table = polars_eda.plot_target_rate_over_time(churns("polars")[[4, 5, 8]], "churned", "signed_up")

    assert capsys.readouterr().out.splitlines() == [
        "1 of 3 rows have a missing signed_up and are left out.",
        "2 of 3 rows have a missing churned and are left out.",
        "No rows to plot.",
    ]
    assert shown_figures == []
    pd.testing.assert_frame_equal(table, no_rates_table())


# --- days_between --------------------------------------------------------------


def test_days_between_buckets_whole_days_with_every_level_in_order():
    table = polars_eda.days_between(updates("polars"), "created", "updated")

    pd.testing.assert_frame_equal(table, updates_days_between())


def test_days_between_gives_pcts_of_the_rows_with_a_first_date_adding_up_to_100():
    table = polars_eda.days_between(updates("polars"), "created", "updated")

    assert table["pct"].sum() == pytest.approx(100)
    assert table["n"].sum() == 12


def test_days_between_rounds_times_of_day_down_to_whole_days():
    table = polars_eda.days_between(pl.DataFrame(UPDATE_TIMES), "created", "updated")

    pd.testing.assert_frame_equal(table, update_times_days_between())


def test_days_between_compares_a_date_column_with_a_datetime_column():
    # The Date column's values are at midnight.
    df = updates("polars").with_columns(pl.col("updated").cast(pl.Datetime))

    table = polars_eda.days_between(df, "created", "updated")

    pd.testing.assert_frame_equal(table, updates_days_between())


def test_days_between_prints_how_many_rows_have_no_first_date(capsys):
    polars_eda.days_between(updates("polars"), "created", "updated")

    assert capsys.readouterr().out.splitlines()[0] == "2 of 14 rows have a missing created and are left out."


def test_days_between_prints_nothing_when_every_row_has_a_first_date(capsys, every_column_printed):
    polars_eda.days_between(pl.DataFrame(UPDATE_TIMES), "created", "updated")

    assert capsys.readouterr().out.strip() == update_times_days_between().round(3).to_string().strip()


def test_days_between_displays_the_table_whole_rounded_to_3_decimals(capsys, every_column_printed):
    with pd.option_context("display.max_rows", 2):
        table = polars_eda.days_between(updates("polars"), "created", "updated")

    out = capsys.readouterr().out
    shown = updates_days_between().round(3).to_string()
    assert out.strip() == f"2 of 14 rows have a missing created and are left out.\n{shown}"
    assert table.loc[0, "pct"] == 100 / 12  # returned at full precision


def test_days_between_with_no_first_dates_lists_every_level_with_n_0(capsys):
    table = polars_eda.days_between(updates("polars")[[12, 13]], "created", "updated")

    pd.testing.assert_frame_equal(table, no_dates_days_between())
    assert capsys.readouterr().out.splitlines()[0] == "2 of 2 rows have a missing created and are left out."


def test_days_between_with_no_rows_lists_every_level_with_n_0():
    table = polars_eda.days_between(updates("polars").head(0), "created", "updated")

    pd.testing.assert_frame_equal(table, no_dates_days_between())


@pytest.mark.parametrize(("first", "second"), [("created", "status"), ("status", "updated")])
def test_days_between_tells_to_parse_a_column_that_is_not_dates_first(first, second):
    with pytest.raises(ValueError, match="'status' is not a date column; parse it into dates first"):
        polars_eda.days_between(updates("polars"), first, second)


@pytest.mark.parametrize(("first", "second"), [("created", "changed"), ("changed", "updated")])
def test_days_between_names_an_unknown_column(first, second):
    with pytest.raises(ValueError, match="'changed'"):
        polars_eda.days_between(updates("polars"), first, second)


def test_days_between_will_not_compare_a_column_with_itself():
    with pytest.raises(ValueError, match="'created' is given as both the first and the second date column"):
        polars_eda.days_between(updates("polars"), "created", "created")


# --- date_summary ------------------------------------------------------------


def test_date_summary_summarises_every_date_column(capsys):
    # Date and Datetime columns, dates with and without times of day, missing dates, and a column with no dates.
    summary = polars_eda.date_summary(visits("polars"))

    pd.testing.assert_frame_equal(summary, visits_date_summary())


def test_date_summary_summarises_only_the_named_columns_in_the_order_named(capsys):
    summary = polars_eda.date_summary(visits("polars"), columns=["cancelled", "joined"])

    pd.testing.assert_frame_equal(summary, visits_date_summary().loc[["cancelled", "joined"]])


@pytest.mark.parametrize("column", ["plan", "left"])
def test_date_summary_names_a_column_that_is_not_a_date_column_or_not_in_the_frame(column):
    with pytest.raises(ValueError, match=f"'{column}'"):
        polars_eda.date_summary(visits("polars"), columns=["joined", column])


def test_date_summary_tells_to_parse_a_column_of_text_first():
    with pytest.raises(ValueError, match="'signed_up' is not a date column; parse it into dates first"):
        polars_eda.date_summary(pl.DataFrame(SIGNUP_TEXT), columns=["signed_up"])


def test_date_summary_rounds_the_mean_and_percentiles_down_to_the_second(capsys):
    summary = polars_eda.date_summary(pl.DataFrame(TICKS))

    pd.testing.assert_frame_equal(summary, ticks_date_summary())


def test_date_summary_reads_a_column_with_a_time_zone_in_that_time_zone(capsys):
    summary = polars_eda.date_summary(zoned_orders("polars"))

    pd.testing.assert_frame_equal(summary, zoned_orders_date_summary())


def test_date_summary_of_a_frame_with_no_date_columns_is_empty_with_its_usual_columns(capsys):
    summary = polars_eda.date_summary(pl.DataFrame(NO_DATES))

    pd.testing.assert_frame_equal(summary, no_date_summary())


def test_date_summary_with_no_rows_gives_a_count_of_0_and_pct_missing_missing(capsys):
    summary = polars_eda.date_summary(visits("polars").head(0), columns=["joined"])

    assert summary.loc["joined", "count"] == 0
    assert pd.isna(summary.loc["joined", "pct_missing"])
    assert summary.loc["joined", ["min", "mean", "max"]].isna().all()


def test_date_summary_displays_the_whole_table_with_a_column_column(every_column_printed, capsys):
    polars_eda.date_summary(visits("polars"))

    # visited's span_days, 3.9375, is shown as 3.938.
    shown = visits_date_summary().rename_axis("column").reset_index().round(3)
    assert capsys.readouterr().out.strip() == shown.to_string().strip()


# --- calendar_counts ---------------------------------------------------------


def test_calendar_counts_counts_every_date_column_by_day_of_week_month_and_year():
    # visited is a Datetime column with times of day; joined and renewed are Date columns.
    table = polars_eda.calendar_counts(shop_visits("polars"))

    pd.testing.assert_frame_equal(table, shop_visits_calendar())


def test_calendar_counts_prints_the_rows_left_out_and_each_column_with_no_dates(capsys):
    polars_eda.calendar_counts(shop_visits("polars"))

    assert capsys.readouterr().out.splitlines()[:3] == [
        "1 of 5 rows have a missing visited and are left out.",
        "5 of 5 rows have a missing renewed and are left out.",
        "renewed has no dates, so it has no rows in the table.",
    ]


def test_calendar_counts_takes_the_named_columns_in_the_order_given():
    table = polars_eda.calendar_counts(shop_visits("polars"), columns=["joined", "visited"])

    pd.testing.assert_frame_equal(table, calendar_table(joined_calendar_rows() + visited_calendar_rows()))


@pytest.mark.parametrize("column", ["store", "closed"])
def test_calendar_counts_names_a_column_that_is_not_a_date_column_or_not_in_the_frame(column):
    with pytest.raises(ValueError, match=f"'{column}'"):
        polars_eda.calendar_counts(shop_visits("polars"), columns=["visited", column])


@pytest.mark.parametrize("columns", [None, []], ids=["no date columns", "none named"])
def test_calendar_counts_with_no_date_columns_returns_an_empty_table(columns):
    table = polars_eda.calendar_counts(shop_visits("polars").select("store"), columns=columns)

    pd.testing.assert_frame_equal(table, calendar_table([]))


def test_calendar_counts_displays_the_table_whole_whatever_the_display_limits(every_column_printed, capsys):
    with pd.option_context("display.max_rows", 10, "display.min_rows", 4):
        polars_eda.calendar_counts(shop_visits("polars"), columns=["joined"])

    assert capsys.readouterr().out.strip() == calendar_table(joined_calendar_rows()).to_string().strip()


def test_calendar_counts_gives_each_part_of_each_column_a_pct_that_adds_up_to_100(churn_pl):
    table = polars_eda.calendar_counts(churn_pl)

    totals = table.groupby(["column", "part"])["pct"].sum()
    assert len(totals) == 9  # dob, signup_date and last_updated, three parts each
    assert totals.to_numpy() == pytest.approx([100.0] * 9)
