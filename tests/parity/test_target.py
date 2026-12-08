"""Parity tests for plot_numeric_by_target, target_rate_table and target_rate_by_segment.

The same hand-built data fed to both packages gives the same summary.
Floats are compared with pandas' default tolerance; the target rate tables'
levels and segments, bucket labels included, are text and must match exactly.
"""

import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import frame
from data.overview import PEOPLE, empty
from data.target import (
    AWKWARD,
    BY_TARGET,
    CLASSES,
    EMPTY_BUCKET,
    GAMES,
    NEGATIVE_ZERO,
    NO_POSITIVES,
    RATES,
    SEGMENTS,
    random_numbers,
)


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    ("data", "target"),
    [
        pytest.param(BY_TARGET, "survived", id="by_target survived"),  # integer 0/1 target
        pytest.param(BY_TARGET, "klass", id="by_target klass"),  # string target with missing values
    ],
)
def test_plot_numeric_by_target_parity(data, target):
    expected = pandas_eda.plot_numeric_by_target(frame(data, "pandas"), target)

    table = polars_eda.plot_numeric_by_target(frame(data, "polars"), target)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    "data, target",
    [
        pytest.param(PEOPLE, "survived", id="people"),  # boolean target, features with null and NaN
        pytest.param(empty, "survived", id="empty"),  # no rows
    ],
)
def test_plot_numeric_by_target_parity_on_people_and_on_no_rows(data, target):
    expected = pandas_eda.plot_numeric_by_target(frame(data, "pandas"), target)

    table = polars_eda.plot_numeric_by_target(frame(data, "polars"), target)

    pd.testing.assert_frame_equal(table, expected)


# --- target_rate_table -------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "target", "options"),
    [
        # every kind of level
        pytest.param(RATES, "survived", {"top_n": 2, "n_buckets": 3}, id="rates, top_n, n_buckets"),
        pytest.param(RATES, "survived", {}, id="rates"),  # default top_n and n_buckets
        pytest.param(RATES, "survived", {"columns": ["fare", "alone"], "n_buckets": 2}, id="rates, columns, n_buckets"),
        pytest.param(GAMES, "won", {}, id="games"),  # True/False target
        # -0.0 as a value and as a bucket edge
        pytest.param(NEGATIVE_ZERO, "y", {"n_buckets": 2}, id="negative_zero, n_buckets"),
        pytest.param(AWKWARD, "y", {}, id="awkward"),  # ties, skew, floats, edges on values, 10 buckets
        pytest.param(AWKWARD, "y", {"n_buckets": 3}, id="awkward, n_buckets 3"),
        pytest.param(AWKWARD, "y", {"n_buckets": 7}, id="awkward, n_buckets 7"),
    ],
)
def test_target_rate_table_parity(data, target, options):
    expected = pandas_eda.target_rate_table(frame(data, "pandas"), target, **options)

    table = polars_eda.target_rate_table(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="no options"),
        pytest.param({"top_n": 3, "n_buckets": 4}, id="top_n, n_buckets"),
    ],
)
def test_target_rate_table_parity_on_the_demo_data(options, churn_pd, churn_pl):
    expected = pandas_eda.target_rate_table(churn_pd, "churned", **options)

    table = polars_eda.target_rate_table(churn_pl, "churned", **options)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "data, target, options",
    [
        pytest.param(PEOPLE, "survived", {}, id="people"),  # boolean target, features with null and NaN
        pytest.param(empty, "survived", {}, id="empty"),  # no rows
    ],
)
def test_target_rate_table_parity_on_people_and_on_no_rows(data, target, options):
    expected = pandas_eda.target_rate_table(frame(data, "pandas"), target, **options)

    table = polars_eda.target_rate_table(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_on_a_single_row():
    expected = pandas_eda.target_rate_table(frame(RATES, "pandas").head(1), "survived")

    table = polars_eda.target_rate_table(frame(RATES, "polars").head(1), "survived")

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_with_integers_missing_only_where_the_target_is():
    # pandas stores k as floats because of row 2, whose target is missing,
    # so its levels are "1.0" and "2.0"; polars shows the same.
    data = {"t": [0, 1, None], "k": [1, 2, None]}

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "t")

    table = polars_eda.target_rate_table(pl.DataFrame(data), "t")

    assert list(table.index.get_level_values("level")) == ["(all rows)", "1.0", "2.0"]
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("seed", range(40))
def test_target_rate_table_parity_on_random_numbers(seed):
    # 301 random rows; the number of buckets changes with the seed (1 to 14).
    # Many quantiles fall exactly on a value, where an edge that is off by
    # the last bit would move rows to the next bucket.
    data = random_numbers(seed)
    n_buckets = seed % 14 + 1

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "y", n_buckets=n_buckets)

    table = polars_eda.target_rate_table(pl.DataFrame(data), "y", n_buckets=n_buckets)

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_parity_with_a_true_false_target_that_has_missing_values():
    # pandas stores True/False with a missing value as objects.
    data = {"won": [True, None, False, True], "hand": ["L", "R", "R", None]}

    expected = pandas_eda.target_rate_table(pd.DataFrame(data), "won")

    table = polars_eda.target_rate_table(pl.DataFrame(data), "won")

    pd.testing.assert_frame_equal(table, expected)


# --- target_rate_by_segment --------------------------------------------------


@pytest.mark.parametrize(
    ("data", "target", "segment", "options"),
    [
        pytest.param(SEGMENTS, "y", "sex", {}, id="segments by sex"),  # categorical segment
        # numeric segment in buckets
        pytest.param(SEGMENTS, "y", "age", {"n_segments": 2}, id="segments by age, n_segments"),
        pytest.param(SEGMENTS, "y", "pclass", {}, id="segments by pclass"),  # numeric segment with few values
        # (other) and (missing) segments
        pytest.param(SEGMENTS, "y", "deck", {"n_segments": 2}, id="segments by deck, n_segments"),
        pytest.param(
            SEGMENTS,
            "y",
            "sex",
            {"columns": ["deck", "age"], "top_n": 2, "n_buckets": 2},
            id="segments by sex, columns, top_n, n_buckets",
        ),
        # boolean segment
        pytest.param(RATES, "survived", "alone", {"top_n": 2, "n_buckets": 3}, id="rates by alone, top_n, n_buckets"),
        # float segment with NaN
        pytest.param(RATES, "survived", "fare", {"n_segments": 3}, id="rates by fare, n_segments"),
        pytest.param(GAMES, "won", "hand", {}, id="games by hand"),  # True/False target
        # an empty segment bucket
        pytest.param(EMPTY_BUCKET, "y", "x", {"n_segments": 3}, id="empty_bucket by x, n_segments"),
        # -0.0 in a segment value
        pytest.param(NEGATIVE_ZERO, "y", "x", {"n_buckets": 2}, id="negative_zero by x, n_buckets"),
        # -0.0 as a segment bucket edge
        pytest.param(NEGATIVE_ZERO, "y", "z", {"n_segments": 2}, id="negative_zero by z, n_segments"),
        pytest.param(AWKWARD, "y", "ties", {}, id="awkward by ties"),  # repeated bucket edges dropped
        pytest.param(AWKWARD, "y", "gaps", {"n_segments": 4}, id="awkward by gaps, n_segments"),
    ],
)
def test_target_rate_by_segment_parity(data, target, segment, options):
    expected = pandas_eda.target_rate_by_segment(frame(data, "pandas"), target, segment, **options)

    table = polars_eda.target_rate_by_segment(frame(data, "polars"), target, segment, **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data.
@pytest.mark.parametrize(
    ("segment", "options"),
    [
        pytest.param("plan", {}, id="by plan"),
        pytest.param("tenure_months", {"top_n": 3, "n_buckets": 4}, id="by tenure_months, top_n, n_buckets"),
        pytest.param("autopay", {}, id="by autopay"),  # boolean segment
        # skewed segment with a -999 sentinel and missing values
        pytest.param("income", {}, id="by income"),
    ],
)
def test_target_rate_by_segment_parity_on_the_demo_data(segment, options, churn_pd, churn_pl):
    expected = pandas_eda.target_rate_by_segment(churn_pd, "churned", segment, **options)

    table = polars_eda.target_rate_by_segment(churn_pl, "churned", segment, **options)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "data, target, segment, options",
    [
        pytest.param(PEOPLE, "survived", "age", {}, id="people"),  # boolean target, features with null and NaN
        pytest.param(empty, "survived", "age", {}, id="empty"),  # no rows
    ],
)
def test_target_rate_by_segment_parity_on_people_and_on_no_rows(data, target, segment, options):
    expected = pandas_eda.target_rate_by_segment(frame(data, "pandas"), target, segment, **options)

    table = polars_eda.target_rate_by_segment(frame(data, "polars"), target, segment, **options)

    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_parity_on_a_single_row():
    expected = pandas_eda.target_rate_by_segment(frame(SEGMENTS, "pandas").head(1), "y", "sex")

    table = polars_eda.target_rate_by_segment(frame(SEGMENTS, "polars").head(1), "y", "sex")

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("seed", range(10))
def test_target_rate_by_segment_parity_on_random_numbers(seed):
    # 301 random rows, split by the skewed feature (1 to 10 segments), so
    # segment and row buckets alike must agree to the last row.
    data = random_numbers(seed)
    n_segments = seed + 1

    expected = pandas_eda.target_rate_by_segment(pd.DataFrame(data), "y", "skewed", n_segments=n_segments)

    table = polars_eda.target_rate_by_segment(pl.DataFrame(data), "y", "skewed", n_segments=n_segments)

    pd.testing.assert_frame_equal(table, expected)


# --- plot_target_rate_by_segment ---------------------------------------------


@pytest.mark.parametrize(
    ("data", "target", "segment", "options"),
    [
        pytest.param(SEGMENTS, "y", "sex", {}, id="segments by sex"),
        pytest.param(
            SEGMENTS,
            "y",
            "age",
            {"columns": ["deck", "pclass"], "n_segments": 2},
            id="segments by age, columns, n_segments",
        ),
    ],
)
def test_plot_target_rate_by_segment_parity(data, target, segment, options, shown_figures):
    # The same figures: titles, levels (rows) and segments (columns), in order.
    pandas_eda.plot_target_rate_by_segment(frame(data, "pandas"), target, segment, **options)
    expected = [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures]
    shown_figures.clear()

    polars_eda.plot_target_rate_by_segment(frame(data, "polars"), target, segment, **options)

    assert [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures] == expected
    assert len(expected) > 0


def test_plot_target_rate_by_segment_parity_on_the_demo_data(churn_pd, churn_pl, shown_figures):
    # The same figures: titles, levels (rows) and segments (columns), in order.
    pandas_eda.plot_target_rate_by_segment(churn_pd, "churned", "plan")
    expected = [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures]
    shown_figures.clear()

    polars_eda.plot_target_rate_by_segment(churn_pl, "churned", "plan")

    assert [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures] == expected
    assert len(expected) > 0


# --- rank_features -----------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "target", "options"),
    [
        # every kind of level
        pytest.param(RATES, "survived", {"top_n": 2, "n_buckets": 3}, id="rates, top_n, n_buckets"),
        pytest.param(RATES, "survived", {}, id="rates"),  # default top_n and n_buckets
        pytest.param(GAMES, "won", {}, id="games"),  # True/False target
        # -0.0 as a value and as a bucket edge
        pytest.param(NEGATIVE_ZERO, "y", {"n_buckets": 2}, id="negative_zero, n_buckets"),
        pytest.param(AWKWARD, "y", {}, id="awkward"),  # ties, skew, floats, gaps with null and NaN
        pytest.param(AWKWARD, "y", {"n_buckets": 3}, id="awkward, n_buckets"),
    ],
)
def test_rank_features_parity(data, target, options):
    expected = pandas_eda.rank_features(frame(data, "pandas"), target, **options)

    table = polars_eda.rank_features(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="no options"),
        pytest.param({"top_n": 3, "n_buckets": 4}, id="top_n, n_buckets"),
    ],
)
def test_rank_features_parity_on_the_demo_data(options, churn_pd, churn_pl):
    expected = pandas_eda.rank_features(churn_pd, "churned", **options)

    table = polars_eda.rank_features(churn_pl, "churned", **options)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "data, target, options",
    [
        pytest.param(PEOPLE, "survived", {}, id="people"),  # boolean target, features with null and NaN
        pytest.param(empty, "survived", {}, id="empty"),  # no rows
    ],
)
def test_rank_features_parity_on_people_and_on_no_rows(data, target, options):
    expected = pandas_eda.rank_features(frame(data, "pandas"), target, **options)

    table = polars_eda.rank_features(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("seed", range(10))
def test_rank_features_parity_on_random_numbers(seed):
    # 301 random rows with 1 to 10 buckets: the same buckets give the same V.
    data = random_numbers(seed)

    expected = pandas_eda.rank_features(pd.DataFrame(data), "y", n_buckets=seed + 1)

    table = polars_eda.rank_features(pl.DataFrame(data), "y", n_buckets=seed + 1)

    pd.testing.assert_frame_equal(table, expected)


# --- woe_table ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "target", "options"),
    [
        # every kind of level
        pytest.param(RATES, "survived", {"top_n": 2, "n_buckets": 3}, id="rates, top_n, n_buckets"),
        pytest.param(RATES, "survived", {}, id="rates"),  # default top_n and n_buckets
        pytest.param(GAMES, "won", {}, id="games"),  # True/False target
        pytest.param(EMPTY_BUCKET, "y", {"n_buckets": 3}, id="empty_bucket, n_buckets"),  # a level with no rows
        # -0.0 as a value and as a bucket edge
        pytest.param(NEGATIVE_ZERO, "y", {"n_buckets": 2}, id="negative_zero, n_buckets"),
        pytest.param(AWKWARD, "y", {}, id="awkward"),  # ties, skew, floats, gaps with null and NaN
    ],
)
def test_woe_table_parity(data, target, options):
    expected = pandas_eda.woe_table(frame(data, "pandas"), target, **options)

    table = polars_eda.woe_table(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


# The demo notebooks' data.
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="no options"),
        pytest.param({"top_n": 3, "n_buckets": 4}, id="top_n, n_buckets"),
    ],
)
def test_woe_table_parity_on_the_demo_data(options, churn_pd, churn_pl):
    expected = pandas_eda.woe_table(churn_pd, "churned", **options)

    table = polars_eda.woe_table(churn_pl, "churned", **options)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "data, target, options",
    [
        pytest.param(PEOPLE, "survived", {}, id="people"),  # boolean target, features with null and NaN
        pytest.param(empty, "survived", {}, id="empty"),  # no rows
    ],
)
def test_woe_table_parity_on_people_and_on_no_rows(data, target, options):
    expected = pandas_eda.woe_table(frame(data, "pandas"), target, **options)

    table = polars_eda.woe_table(frame(data, "polars"), target, **options)

    pd.testing.assert_frame_equal(table, expected)


# --- target_summary ----------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "target"),
    [
        pytest.param(CLASSES, "churned", id="classes"),  # two classes and a missing target
        pytest.param(GAMES, "won", id="games"),  # True/False target
        pytest.param(NO_POSITIVES, "y", id="no_positives"),  # a single class
        pytest.param(AWKWARD, "y", id="awkward"),  # a missing target in the last row
    ],
)
def test_target_summary_parity(data, target, capsys):
    expected = pandas_eda.target_summary(frame(data, "pandas"), target)
    expected_out = capsys.readouterr().out

    table = polars_eda.target_summary(frame(data, "polars"), target)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_out


def test_target_summary_parity_on_the_demo_data(churn_pd, churn_pl, capsys):
    expected = pandas_eda.target_summary(churn_pd, "churned")
    expected_out = capsys.readouterr().out

    table = polars_eda.target_summary(churn_pl, "churned")

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_out


@pytest.mark.parametrize(
    "data, target",
    [
        pytest.param(PEOPLE, "survived", id="people"),  # boolean target
        pytest.param(empty, "survived", id="empty"),  # no rows
    ],
)
def test_target_summary_parity_on_people_and_on_no_rows(data, target, capsys):
    expected = pandas_eda.target_summary(frame(data, "pandas"), target)
    expected_out = capsys.readouterr().out

    table = polars_eda.target_summary(frame(data, "polars"), target)

    pd.testing.assert_frame_equal(table, expected)
    assert capsys.readouterr().out == expected_out
