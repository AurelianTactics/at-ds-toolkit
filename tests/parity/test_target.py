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


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize(
    "frame, target",
    [
        ("by_target", "survived"),  # integer 0/1 target
        ("by_target", "klass"),  # string target with missing values
    ],
)
def test_plot_numeric_by_target_parity(frame, target, request):
    expected = pandas_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pd"), target)

    table = polars_eda.plot_numeric_by_target(request.getfixturevalue(f"{frame}_pl"), target)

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
    "frame, target, options",
    [
        ("rates", "survived", {"top_n": 2, "n_buckets": 3}),  # every kind of level
        ("rates", "survived", {}),  # default top_n and n_buckets
        ("rates", "survived", {"columns": ["fare", "alone"], "n_buckets": 2}),
        ("games", "won", {}),  # True/False target
        ("negative_zero", "y", {"n_buckets": 2}),  # -0.0 as a value and as a bucket edge
        ("awkward", "y", {}),  # ties, skew, floats, edges on values, 10 buckets
        ("awkward", "y", {"n_buckets": 3}),
        ("awkward", "y", {"n_buckets": 7}),
        ("churn", "churned", {}),  # the demo notebooks' data
        ("churn", "churned", {"top_n": 3, "n_buckets": 4}),
    ],
)
def test_target_rate_table_parity(frame, target, options, request):
    expected = pandas_eda.target_rate_table(request.getfixturevalue(f"{frame}_pd"), target, **options)

    table = polars_eda.target_rate_table(request.getfixturevalue(f"{frame}_pl"), target, **options)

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


def test_target_rate_table_parity_on_a_single_row(rates_pd, rates_pl):
    expected = pandas_eda.target_rate_table(rates_pd.head(1), "survived")

    table = polars_eda.target_rate_table(rates_pl.head(1), "survived")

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
def test_target_rate_table_parity_on_random_numbers(seed, random_numbers):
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
    "frame, target, segment, options",
    [
        ("segments", "y", "sex", {}),  # categorical segment
        ("segments", "y", "age", {"n_segments": 2}),  # numeric segment in buckets
        ("segments", "y", "pclass", {}),  # numeric segment with few values
        ("segments", "y", "deck", {"n_segments": 2}),  # (other) and (missing) segments
        ("segments", "y", "sex", {"columns": ["deck", "age"], "top_n": 2, "n_buckets": 2}),
        ("rates", "survived", "alone", {"top_n": 2, "n_buckets": 3}),  # boolean segment
        ("rates", "survived", "fare", {"n_segments": 3}),  # float segment with NaN
        ("games", "won", "hand", {}),  # True/False target
        ("empty_bucket", "y", "x", {"n_segments": 3}),  # an empty segment bucket
        ("negative_zero", "y", "x", {"n_buckets": 2}),  # -0.0 in a segment value
        ("negative_zero", "y", "z", {"n_segments": 2}),  # -0.0 as a segment bucket edge
        ("awkward", "y", "ties", {}),  # repeated bucket edges dropped
        ("awkward", "y", "gaps", {"n_segments": 4}),
        ("churn", "churned", "plan", {}),  # the demo notebooks' data
        ("churn", "churned", "tenure_months", {"top_n": 3, "n_buckets": 4}),
        ("churn", "churned", "autopay", {}),  # boolean segment
        ("churn", "churned", "income", {}),  # skewed segment with a -999 sentinel and missing values
    ],
)
def test_target_rate_by_segment_parity(frame, target, segment, options, request):
    expected = pandas_eda.target_rate_by_segment(request.getfixturevalue(f"{frame}_pd"), target, segment, **options)

    table = polars_eda.target_rate_by_segment(request.getfixturevalue(f"{frame}_pl"), target, segment, **options)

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


def test_target_rate_by_segment_parity_on_a_single_row(segments_pd, segments_pl):
    expected = pandas_eda.target_rate_by_segment(segments_pd.head(1), "y", "sex")

    table = polars_eda.target_rate_by_segment(segments_pl.head(1), "y", "sex")

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("seed", range(10))
def test_target_rate_by_segment_parity_on_random_numbers(seed, random_numbers):
    # 301 random rows, split by the skewed feature (1 to 10 segments), so
    # segment and row buckets alike must agree to the last row.
    data = random_numbers(seed)
    n_segments = seed + 1

    expected = pandas_eda.target_rate_by_segment(pd.DataFrame(data), "y", "skewed", n_segments=n_segments)

    table = polars_eda.target_rate_by_segment(pl.DataFrame(data), "y", "skewed", n_segments=n_segments)

    pd.testing.assert_frame_equal(table, expected)


# --- plot_target_rate_by_segment ---------------------------------------------


@pytest.mark.parametrize(
    "frame, target, segment, options",
    [
        ("segments", "y", "sex", {}),
        ("segments", "y", "age", {"columns": ["deck", "pclass"], "n_segments": 2}),
        ("churn", "churned", "plan", {}),  # the demo notebooks' data
    ],
)
def test_plot_target_rate_by_segment_parity(frame, target, segment, options, request, shown_figures):
    # The same figures: titles, levels (rows) and segments (columns), in order.
    pandas_eda.plot_target_rate_by_segment(request.getfixturevalue(f"{frame}_pd"), target, segment, **options)
    expected = [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures]
    shown_figures.clear()

    polars_eda.plot_target_rate_by_segment(request.getfixturevalue(f"{frame}_pl"), target, segment, **options)

    assert [(f["titles"], f["xticklabels"], f["yticklabels"]) for f in shown_figures] == expected
    assert len(expected) > 0


# --- rank_features -----------------------------------------------------------


@pytest.mark.parametrize(
    "frame, target, options",
    [
        ("rates", "survived", {"top_n": 2, "n_buckets": 3}),  # every kind of level
        ("rates", "survived", {}),  # default top_n and n_buckets
        ("games", "won", {}),  # True/False target
        ("negative_zero", "y", {"n_buckets": 2}),  # -0.0 as a value and as a bucket edge
        ("awkward", "y", {}),  # ties, skew, floats, gaps with null and NaN
        ("awkward", "y", {"n_buckets": 3}),
        ("churn", "churned", {}),  # the demo notebooks' data
        ("churn", "churned", {"top_n": 3, "n_buckets": 4}),
    ],
)
def test_rank_features_parity(frame, target, options, request):
    expected = pandas_eda.rank_features(request.getfixturevalue(f"{frame}_pd"), target, **options)

    table = polars_eda.rank_features(request.getfixturevalue(f"{frame}_pl"), target, **options)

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
def test_rank_features_parity_on_random_numbers(seed, random_numbers):
    # 301 random rows with 1 to 10 buckets: the same buckets give the same V.
    data = random_numbers(seed)

    expected = pandas_eda.rank_features(pd.DataFrame(data), "y", n_buckets=seed + 1)

    table = polars_eda.rank_features(pl.DataFrame(data), "y", n_buckets=seed + 1)

    pd.testing.assert_frame_equal(table, expected)


# --- woe_table ---------------------------------------------------------------


@pytest.mark.parametrize(
    "frame, target, options",
    [
        ("rates", "survived", {"top_n": 2, "n_buckets": 3}),  # every kind of level
        ("rates", "survived", {}),  # default top_n and n_buckets
        ("games", "won", {}),  # True/False target
        ("empty_bucket", "y", {"n_buckets": 3}),  # a level with no rows
        ("negative_zero", "y", {"n_buckets": 2}),  # -0.0 as a value and as a bucket edge
        ("awkward", "y", {}),  # ties, skew, floats, gaps with null and NaN
        ("churn", "churned", {}),  # the demo notebooks' data
        ("churn", "churned", {"top_n": 3, "n_buckets": 4}),
    ],
)
def test_woe_table_parity(frame, target, options, request):
    expected = pandas_eda.woe_table(request.getfixturevalue(f"{frame}_pd"), target, **options)

    table = polars_eda.woe_table(request.getfixturevalue(f"{frame}_pl"), target, **options)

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
    "frame, target",
    [
        ("classes", "churned"),  # two classes and a missing target
        ("games", "won"),  # True/False target
        ("no_positives", "y"),  # a single class
        ("awkward", "y"),  # a missing target in the last row
        ("churn", "churned"),  # the demo notebooks' data
    ],
)
def test_target_summary_parity(frame, target, request, capsys):
    expected = pandas_eda.target_summary(request.getfixturevalue(f"{frame}_pd"), target)
    expected_out = capsys.readouterr().out

    table = polars_eda.target_summary(request.getfixturevalue(f"{frame}_pl"), target)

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
