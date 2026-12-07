"""Tests for findings in pandas_eda."""

import pandas as pd
import pytest

from at_ds_toolkit.eda import pandas_eda
from data.findings import TARGET_CHECKS_SKIPPED


# --- possible leakage --------------------------------------------------------


def test_findings_names_a_feature_whose_auc_or_cramers_v_is_too_good_possible_leakage(
    leakage_pd, leakage_found
):
    table = pandas_eda.findings(leakage_pd, "churned")

    pd.testing.assert_frame_equal(table, leakage_found)


def test_findings_leakage_auc_moves_both_auc_thresholds(leakage_pd):
    table = pandas_eda.findings(leakage_pd, "churned", leakage_auc=0.93)

    assert table["column"].tolist() == ["score", "near_score", "risk", "near_risk", "channel"]
    assert table["detail"].tolist()[1] == "auc 0.94 (0.93 or more)"
    assert table["detail"].tolist()[3] == "auc 0.06 (0.07 or less)"


def test_findings_leakage_cramers_v_moves_the_threshold_and_the_detail_gives_every_score_set_off(
    leakage_pd,
):
    table = pandas_eda.findings(leakage_pd, "churned", leakage_cramers_v=0.89)

    assert table["column"].tolist() == ["score", "near_score", "risk", "near_risk", "channel"]
    assert table["detail"].tolist()[0] == "auc 0.96 (0.95 or more); cramers_v 0.894 (0.89 or more)"
    assert table["detail"].tolist()[1] == "cramers_v 0.894 (0.89 or more)"


# --- level far from baseline -------------------------------------------------


def test_findings_names_a_feature_with_a_level_of_100_rows_at_double_or_half_the_baseline(
    far_levels_pd, far_levels_found
):
    table = pandas_eda.findings(far_levels_pd, "churned")

    pd.testing.assert_frame_equal(table, far_levels_found)


def test_findings_min_level_rows_moves_the_threshold(far_levels_pd):
    table = pandas_eda.findings(far_levels_pd, "churned", min_level_rows=99)

    assert table["column"].tolist() == ["region", "plan", "referrer"]
    assert table["detail"].tolist()[1] == (
        "level 'pro' has a target rate of 0.455 against a baseline of 0.2, "
        "in 99 of 400 rows (24.8%); no other level qualifies"
    )


def test_findings_level_ratio_moves_the_threshold(far_levels_pd):
    # At 1.5, far means a rate of 0.3 or more, or 0.133 or less: basic (0.116),
    # ad and friend (0.107) join.
    table = pandas_eda.findings(far_levels_pd, "churned", level_ratio=1.5)

    assert table["column"].tolist() == ["region", "plan", "referrer"]
    assert table["detail"].tolist()[2] == (
        "level '(missing)' has a target rate of 0.48 against a baseline of 0.2, "
        "in 100 of 400 rows (25.0%); 2 more levels qualify"
    )


def test_findings_top_n_forms_the_levels_so_other_counts_as_a_level(far_levels_pd):
    # With top_n=2, region's levels are north, east (ties go to the value that
    # sorts first) and (other), which holds south's 100 rows (rate 0.08).
    table = pandas_eda.findings(far_levels_pd, "churned", top_n=2)

    assert table["detail"].tolist()[0] == (
        "level '(other)' has a target rate of 0.08 against a baseline of 0.2, "
        "in 100 of 400 rows (25.0%); 1 more level qualifies"
    )


def test_findings_with_a_target_of_one_class_finds_no_level_far_from_baseline(far_levels_pd):
    table = pandas_eda.findings(far_levels_pd.assign(churned=0), "churned")

    assert "level far from baseline" not in table["check"].tolist()


# --- the target --------------------------------------------------------------


def test_findings_with_no_target_prints_that_the_target_checks_were_skipped(leakage_pd, capsys):
    table = pandas_eda.findings(leakage_pd)

    assert capsys.readouterr().out == f"{TARGET_CHECKS_SKIPPED}\nNo findings.\n"
    assert table.empty


def test_findings_with_a_target_prints_no_skipped_line(leakage_pd, capsys):
    pandas_eda.findings(leakage_pd[["churned", "near_score"]], "churned")

    assert capsys.readouterr().out == "No findings.\n"


def test_findings_with_a_target_that_is_not_binary_raises_the_error_of_target_rate_table(
    nothing_to_find_pd,
):
    with pytest.raises(ValueError, match="Target 'id' must hold only 0/1 integers or True/False."):
        pandas_eda.findings(nothing_to_find_pd, "id")


def test_findings_with_a_target_does_not_change_the_data(far_levels_pd):
    before = far_levels_pd.copy()

    pandas_eda.findings(far_levels_pd, "churned")

    pd.testing.assert_frame_equal(far_levels_pd, before)


# --- constant ----------------------------------------------------------------


def test_findings_names_a_column_with_a_single_distinct_non_missing_value_constant(
    constant_pd, constant_found
):
    table = pandas_eda.findings(constant_pd)

    pd.testing.assert_frame_equal(table, constant_found)


# --- near constant -----------------------------------------------------------


def test_findings_names_a_column_whose_most_frequent_value_fills_99_pct_of_rows_near_constant(
    near_constant_pd, near_constant_found
):
    table = pandas_eda.findings(near_constant_pd)

    pd.testing.assert_frame_equal(table, near_constant_found)


def test_findings_near_constant_pct_moves_the_threshold(near_constant_pd):
    table = pandas_eda.findings(near_constant_pd, near_constant_pct=98)

    near_constant = table[table["check"] == "near constant"]
    assert near_constant["column"].tolist() == ["plan", "region", "is_test"]
    assert near_constant["detail"].iloc[1] == "most frequent value 'north', in 98 of 100 rows (98.0%)"


def test_findings_writes_a_date_at_midnight_as_its_day(constant_dates_pd, constant_dates_found):
    table = pandas_eda.findings(constant_dates_pd)

    pd.testing.assert_frame_equal(table, constant_dates_found)


# --- mostly missing ----------------------------------------------------------


def test_findings_names_a_column_missing_in_half_of_its_rows_or_more_mostly_missing(
    mostly_missing_pd, mostly_missing_found
):
    table = pandas_eda.findings(mostly_missing_pd)

    pd.testing.assert_frame_equal(table, mostly_missing_found)


def test_findings_mostly_missing_pct_moves_the_threshold(mostly_missing_pd):
    table = pandas_eda.findings(mostly_missing_pd, mostly_missing_pct=40)

    assert table["column"].tolist() == ["referrer", "notes", "weight"]
    assert table["detail"].iloc[1] == "missing in 4 of 10 rows (40.0%)"


# --- possible sentinel -------------------------------------------------------


def test_findings_names_a_sentinel_at_the_end_of_a_numeric_range_or_in_a_categorical_column(
    planted_sentinels_pd, planted_sentinels_found
):
    table = pandas_eda.findings(planted_sentinels_pd)

    pd.testing.assert_frame_equal(table, planted_sentinels_found)


def test_findings_sentinels_replace_the_default_list(planted_sentinels_pd, findings_table):
    table = pandas_eda.findings(planted_sentinels_pd, sentinels=[0, " N/A"])

    expected = findings_table([("plan", "possible sentinel", "value 'n/a' in 1 of 12 rows (8.3%)")])
    pd.testing.assert_frame_equal(table, expected)


# --- few distinct values -----------------------------------------------------


def test_findings_names_a_numeric_column_with_3_to_10_distinct_values_with_the_line_to_treat_it_as_categorical(
    few_distinct_pd, few_distinct_found
):
    table = pandas_eda.findings(few_distinct_pd)

    pd.testing.assert_frame_equal(table, few_distinct_found("pandas"))


def test_findings_max_distinct_moves_the_threshold(few_distinct_pd):
    table = pandas_eda.findings(few_distinct_pd, max_distinct=9)

    assert table["column"].tolist() == ["rating"]


# --- similar levels ----------------------------------------------------------


def test_findings_names_a_categorical_column_with_similar_levels_and_counts_its_groups(
    similar_levels_pd, similar_levels_found
):
    table = pandas_eda.findings(similar_levels_pd)

    pd.testing.assert_frame_equal(table, similar_levels_found)


# --- duplicate column --------------------------------------------------------


def test_findings_names_a_column_with_the_same_values_and_missing_rows_as_an_earlier_one_of_its_kind(
    duplicate_columns_pd, duplicate_columns_found
):
    table = pandas_eda.findings(duplicate_columns_pd)

    pd.testing.assert_frame_equal(table, duplicate_columns_found)


# --- strong correlation ------------------------------------------------------


def test_findings_names_a_pair_of_numeric_columns_correlated_at_0_9_or_more_either_sign(
    strong_correlation_pd, strong_correlation_found
):
    table = pandas_eda.findings(strong_correlation_pd)

    pd.testing.assert_frame_equal(table, strong_correlation_found)


def test_findings_min_correlation_moves_the_threshold(strong_correlation_pd):
    table = pandas_eda.findings(strong_correlation_pd, min_correlation=0.85)

    assert table["detail"].tolist() == [
        "correlation 0.953 with 'up'",
        "correlation 0.89 with 'noisy'",
        "correlation -0.912 with 'down'",
        "correlation -0.869 with 'down'",
    ]
    assert table["column"].tolist() == ["x", "x", "x", "up"]


# --- missing together --------------------------------------------------------


def test_findings_names_a_pair_of_columns_whose_missing_rows_match_at_0_9_or_more_positive_only(
    missing_together_pd, missing_together_found
):
    table = pandas_eda.findings(missing_together_pd)

    pd.testing.assert_frame_equal(table, missing_together_found)


def test_findings_min_missing_together_moves_the_threshold(missing_together_pd):
    table = pandas_eda.findings(missing_together_pd, min_missing_together=0.85)

    together = table[table["check"] == "missing together"]
    assert together["column"].tolist() == ["device", "device", "version"]
    assert together["detail"].tolist()[1:] == [
        "correlation 0.866 with 'screen', both missing in 4 of 20 rows (20.0%)",
        "correlation 0.866 with 'screen', both missing in 4 of 20 rows (20.0%)",
    ]


# --- the table ---------------------------------------------------------------


def test_findings_with_nothing_found_prints_so_and_returns_an_empty_table(
    nothing_to_find_pd, findings_table, capsys
):
    table = pandas_eda.findings(nothing_to_find_pd)

    assert capsys.readouterr().out == f"{TARGET_CHECKS_SKIPPED}\nNo findings.\n"
    pd.testing.assert_frame_equal(table, findings_table([]))


def test_findings_with_no_rows_finds_nothing(empty_pd, findings_table, capsys):
    table = pandas_eda.findings(empty_pd)

    assert capsys.readouterr().out == f"{TARGET_CHECKS_SKIPPED}\nNo findings.\n"
    pd.testing.assert_frame_equal(table, findings_table([]))


def test_findings_an_all_missing_column_is_mostly_missing_and_not_constant(
    all_missing_column_pd, all_missing_column_found
):
    table = pandas_eda.findings(all_missing_column_pd)

    pd.testing.assert_frame_equal(table, all_missing_column_found)


def test_findings_does_not_change_the_data(planted_sentinels_pd):
    before = planted_sentinels_pd.copy()

    pandas_eda.findings(planted_sentinels_pd)

    pd.testing.assert_frame_equal(planted_sentinels_pd, before)


def test_findings_displays_the_whole_table_with_no_index_column_added(
    few_distinct_pd, every_column_printed, capsys
):
    table = pandas_eda.findings(few_distinct_pd)

    # Each detail is shown whole, never cut short with "...".
    with pd.option_context("display.max_colwidth", None):
        assert capsys.readouterr().out.strip() == f"{TARGET_CHECKS_SKIPPED}\n{table.to_string()}".strip()


# --- the demo data -----------------------------------------------------------


def test_findings_on_the_demo_data_finds_its_planted_mess(churn_pd):
    table = pandas_eda.findings(churn_pd)

    found = set(zip(table["column"], table["check"]))
    assert {
        ("country", "constant"),
        ("data_version", "constant"),
        ("account_type", "near constant"),
        ("is_test", "near constant"),
        ("exit_survey_score", "mostly missing"),
        ("exit_survey_score", "few distinct values"),
        ("referral_source", "similar levels"),
        ("tenure_months", "strong correlation"),
        ("device_os", "missing together"),
    } <= found
    pairs = table[table["check"].isin(["strong correlation", "missing together"])]
    assert pairs["detail"].tolist() == [
        "correlation 1.0 with 'tenure_years'",
        "correlation 1.0 with 'app_version', both missing in 1,008 of 5,000 rows (20.2%)",
    ]
    sentinels = table[table["check"] == "possible sentinel"]
    income = sentinels[sentinels["column"] == "income"]
    assert "value -999.0 in 195 of 5,000 rows (3.9%)" in income["detail"].tolist()


def test_findings_on_the_demo_data_finds_the_leaking_exit_survey_score_with_its_far_missing_level(
    churn_pd,
):
    table = pandas_eda.findings(churn_pd, "churned")

    exit_survey = table[table["column"] == "exit_survey_score"]
    assert exit_survey["check"].tolist()[:2] == ["possible leakage", "level far from baseline"]
    assert exit_survey["detail"].tolist()[1].startswith("level '(missing)' has a target rate of 0.0 ")
    assert "churned" not in table[table["check"].isin(["possible leakage", "level far from baseline"])]["column"].tolist()
