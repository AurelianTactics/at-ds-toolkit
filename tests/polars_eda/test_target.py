"""Tests for plot_numeric_by_target and target_rate_table in polars_eda."""

import math
import re

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pytest
import seaborn as sns

from at_ds_toolkit.eda import polars_eda

from data.target import (
    ALL_POSITIVES,
    BY_TARGET,
    CLASSES,
    EMPTY_BUCKET,
    GAMES,
    LOW_BASELINE,
    NEGATIVE_ZERO,
    NO_POSITIVES,
    RATES,
    SEGMENTS,
    by_age_table,
    by_deck_display,
    by_deck_table,
    by_klass,
    by_klass_display,
    by_sex_table,
    by_survived,
    class_table,
    classes_summary,
    ranking,
    rate_table,
    rates_display,
    rates_ranking,
    rates_ranking_display,
    rates_table,
    rates_woe,
    rates_woe_display,
    segment_table,
    woe_rows,
)


@pytest.mark.usefixtures("shown_figures")
def test_plot_numeric_by_target_returns_mean_and_median_per_integer_class():
    table = polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "survived")

    pd.testing.assert_frame_equal(table, by_survived())


@pytest.mark.usefixtures("shown_figures")
def test_plot_numeric_by_target_with_a_string_target_leaves_out_rows_where_it_is_missing():
    # klass is missing in two rows, "second" has a single row, fare has a
    # null and a NaN, and the numeric column survived becomes a feature.
    table = polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "klass")

    pd.testing.assert_frame_equal(table, by_klass())


@pytest.mark.usefixtures("shown_figures")
def test_plot_numeric_by_target_displays_the_table_rounded_to_3_decimals(capsys):
    polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "klass")

    out = capsys.readouterr().out
    assert out.strip() == by_klass_display().to_string().strip()
    assert "e+" not in out and "e-" not in out


@pytest.mark.usefixtures("shown_figures")
@pytest.mark.parametrize("target", ["mean", "median"])
def test_plot_numeric_by_target_with_a_target_named_like_a_table_column(target):
    # Class 0 holds x 1 and 3, class 1 holds x 2 and 4.
    df = pl.DataFrame({target: [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]})

    table = polars_eda.plot_numeric_by_target(df, target)

    expected = pd.DataFrame({"feature": ["x", "x"], "class": [0, 1], "mean": [2.0, 3.0], "median": [2.0, 3.0]})
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_shows_one_8_by_4_inch_figure_per_feature_never_the_target(shown_figures):
    polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "survived")

    assert [figure["titles"] for figure in shown_figures] == [["age"], ["fare"]]
    assert [figure["xticklabels"] for figure in shown_figures] == [["0", "1"], ["0", "1"]]
    assert [figure["size"] for figure in shown_figures] == [(8.0, 4.0), (8.0, 4.0)]
    assert plt.get_fignums() == []


def test_plot_numeric_by_target_draws_no_class_for_a_missing_target(shown_figures):
    polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "klass")

    assert shown_figures[0]["xticklabels"] == ["first", "second", "third"]


def test_plot_numeric_by_target_restricts_plot_and_table_to_named_columns(shown_figures):
    table = polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "survived", columns=["fare"])

    assert [figure["titles"] for figure in shown_figures] == [["fare"]]
    expected = by_survived()
    expected = expected[expected["feature"] == "fare"].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_draws_and_summarises_a_column_named_twice_once(shown_figures):
    table = polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), "survived", columns=["fare", "fare"])

    assert [figure["titles"] for figure in shown_figures] == [["fare"]]
    expected = by_survived()
    expected = expected[expected["feature"] == "fare"].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_samples_the_plot_but_not_the_table_of_a_large_frame(shown_figures):
    # 1,000 rows: x is the row number, the target is even (0) or odd (1).
    # Class 0 holds 0 2 ... 998, mean and median 499; class 1 holds
    # 1 3 ... 999, mean and median 500.
    df = pl.DataFrame({"x": list(range(1000)), "parity": [i % 2 for i in range(1000)]})

    table = polars_eda.plot_numeric_by_target(df, "parity", max_rows=100)

    assert [figure["titles"] for figure in shown_figures] == [["x (sample of 100 of 1,000 rows)"]]
    expected = pd.DataFrame({"feature": ["x", "x"], "class": [0, 1], "mean": [499.0, 500.0], "median": [499.0, 500.0]})
    pd.testing.assert_frame_equal(table, expected)


def test_plot_numeric_by_target_says_sample_in_every_figure_title(shown_figures):
    # 1,000 rows with a target; x has values, y has none.
    df = pl.DataFrame(
        {
            "x": list(range(1000)),
            "y": pl.Series([None] * 1000, dtype=pl.Float64),
            "parity": [i % 2 for i in range(1000)],
        }
    )

    polars_eda.plot_numeric_by_target(df, "parity", max_rows=100)

    assert [figure["titles"] for figure in shown_figures] == [
        ["x (sample of 100 of 1,000 rows)"],
        ["y (all missing) (sample of 100 of 1,000 rows)"],
    ]
    assert plt.get_fignums() == []


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["age", "height"], "'height' is not in the DataFrame"),
        ("survived", ["name"], "'name' is not a numeric feature"),
        ("survived", ["survived"], "'survived' is not a numeric feature"),
    ],
)
def test_plot_numeric_by_target_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET), target, columns=columns)


def test_plot_numeric_by_target_with_no_numeric_features_displays_the_empty_table_and_draws_nothing(
    capsys, shown_figures
):
    polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET).select("survived", "klass", "name"), "survived")

    out = capsys.readouterr().out
    assert out.startswith("No numeric features to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []
    assert shown_figures == []


def test_plot_numeric_by_target_with_no_rows_displays_the_empty_table_and_draws_nothing(capsys, shown_figures):
    polars_eda.plot_numeric_by_target(pl.DataFrame(BY_TARGET).head(0), "survived")

    out = capsys.readouterr().out
    assert out.startswith("No rows to plot.\n")
    assert "Columns: [feature, class, mean, median]" in out
    assert plt.get_fignums() == []
    assert shown_figures == []


def test_plot_numeric_by_target_on_an_all_missing_feature(shown_figures):
    df = pl.DataFrame(BY_TARGET).with_columns(unrecorded=pl.lit(None, dtype=pl.Float64))

    table = polars_eda.plot_numeric_by_target(df, "survived", columns=["unrecorded"])

    assert [figure["titles"] for figure in shown_figures] == [["unrecorded (all missing)"]]
    assert [figure["size"] for figure in shown_figures] == [(8.0, 4.0)]
    assert table["mean"].isna().all() and table["median"].isna().all()


# --- target_rate_table -------------------------------------------------------


def test_target_rate_table_shows_each_level_of_each_feature():
    # Covers (other), (missing) from a null and from a NaN, numeric buckets,
    # a numeric feature with few values, a boolean feature, a skipped
    # datetime and a dropped missing target. Worked by hand in data/target.py.
    table = polars_eda.target_rate_table(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    pd.testing.assert_frame_equal(table, rates_table())


def test_target_rate_table_displays_feature_and_level_as_columns_rounded_to_3_decimals(capsys, every_column_printed):
    table = polars_eda.target_rate_table(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    out = capsys.readouterr().out
    assert out.strip() == rates_display().to_string().strip()
    assert "e+" not in out and "e-" not in out
    pd.testing.assert_frame_equal(table, rates_table())


def test_target_rate_table_with_columns_shows_only_those_features_in_that_order():
    table = polars_eda.target_rate_table(
        pl.DataFrame(RATES), "survived", columns=["sibsp", "deck"], top_n=2, n_buckets=3
    )

    expected = rates_table().loc[["(all rows)", "sibsp", "deck"]]
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_default_top_n_and_n_buckets():
    # deck has 4 values, fewer than 10: B 3, C 3, then D and E with 1 each
    # (D sorts first), no (other). fare has 9 distinct values, not more than
    # 10, so each value is a level, written as text ("2.0").
    table = polars_eda.target_rate_table(pl.DataFrame(RATES), "survived", columns=["deck", "fare"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("deck", "B", 3, 30.0, 3, 1.0),
            ("deck", "C", 3, 30.0, 1, 1 / 3),
            ("deck", "D", 1, 10.0, 0, 0.0),
            ("deck", "E", 1, 10.0, 0, 0.0),
            ("deck", "(missing)", 2, 20.0, 1, 0.5),
            ("fare", "2.0", 1, 10.0, 1, 1.0),
            ("fare", "4.0", 1, 10.0, 1, 1.0),
            ("fare", "6.0", 1, 10.0, 1, 1.0),
            ("fare", "8.0", 1, 10.0, 1, 1.0),
            ("fare", "10.0", 1, 10.0, 0, 0.0),
            ("fare", "12.0", 1, 10.0, 1, 1.0),
            ("fare", "14.0", 1, 10.0, 0, 0.0),
            ("fare", "16.0", 1, 10.0, 0, 0.0),
            ("fare", "18.0", 1, 10.0, 0, 0.0),
            ("fare", "(missing)", 1, 10.0, 0, 0.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_labels_an_integer_feature_with_nulls_as_pandas_does():
    # pandas stores integers with missing values as floats, so its levels are
    # "1.0" and "2.0"; the polars version shows the same. Rows: k 1 (target 0),
    # k 2 (target 1), k null (target 1).
    df = pl.DataFrame({"t": [0, 1, 1], "k": [1, 2, None]})

    table = polars_eda.target_rate_table(df, "t")

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 3, 100.0, 2, 2 / 3),
            ("k", "1.0", 1, 100 / 3, 0, 0.0),
            ("k", "2.0", 1, 100 / 3, 1, 1.0),
            ("k", "(missing)", 1, 100 / 3, 1, 1.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_shows_a_bucket_with_no_rows():
    # Worked by hand in data/target.py: ties leave the middle bucket empty.
    table = polars_eda.target_rate_table(pl.DataFrame(EMPTY_BUCKET), "y", n_buckets=3)

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 8, 100.0, 4, 0.5),
            ("x", "(-0.001, 1.0]", 5, 62.5, 3, 0.6),
            ("x", "(1.0, 1.667]", 0, 0.0, 0, float("nan")),
            ("x", "(1.667, 9.0]", 3, 37.5, 1, 1 / 3),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_shows_negative_zero_as_zero():
    # Worked by hand in data/target.py: -0.0 and 0.0 are one level, "0.0",
    # both as a value (x) and as a bucket edge (z).
    table = polars_eda.target_rate_table(pl.DataFrame(NEGATIVE_ZERO), "y", n_buckets=2)

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 6, 100.0, 3, 0.5),
            ("x", "0.0", 3, 50.0, 2, 2 / 3),
            ("x", "1.0", 3, 50.0, 1, 1 / 3),
            ("z", "(-2.001, 0.0]", 4, 400 / 6, 2, 0.5),
            ("z", "(0.0, 2.0]", 2, 200 / 6, 1, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_a_true_false_target():
    table = polars_eda.target_rate_table(pl.DataFrame(GAMES), "won")

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 4, 100.0, 3, 0.75),
            ("hand", "L", 2, 50.0, 2, 1.0),
            ("hand", "R", 2, 50.0, 1, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("target", ["deck", "sibsp", "fare"])
def test_target_rate_table_rejects_a_target_that_is_not_binary(target):
    # deck holds text, sibsp holds 0 1 2, fare holds other numbers.
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        polars_eda.target_rate_table(pl.DataFrame(RATES), target)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["deck", "cabin"], "'cabin' is not in the DataFrame"),
        ("survived", ["boarded"], "'boarded' is not a categorical or numeric feature"),
        ("survived", ["survived"], "'survived' is not a categorical or numeric feature"),
    ],
)
def test_target_rate_table_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.target_rate_table(pl.DataFrame(RATES), target, columns=columns)


def test_target_rate_table_on_an_empty_frame_shows_only_the_all_rows_row():
    table = polars_eda.target_rate_table(pl.DataFrame(RATES).head(0), "survived")

    expected = rate_table([("(all rows)", "(all rows)", 0, float("nan"), 0, float("nan"))])
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_a_target_of_one_class_has_rates_of_zero():
    # Every known target becomes 0; row 10's target stays missing.
    df = pl.DataFrame(RATES).with_columns(pl.col("survived") * 0)

    table = polars_eda.target_rate_table(df, "survived", top_n=2, n_buckets=3)

    expected = rates_table().assign(n_positive=0, target_rate=0.0)
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_all_missing_features_shows_one_missing_level():
    # cabin is never present (polars Null), weight a float that is always NaN.
    df = pl.DataFrame(RATES).with_columns(cabin=pl.lit(None), weight=pl.lit(float("nan")))

    table = polars_eda.target_rate_table(df, "survived", columns=["cabin", "weight"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("cabin", "(missing)", 10, 100.0, 5, 0.5),
            ("weight", "(missing)", 10, 100.0, 5, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_constant_features_shows_one_level():
    df = pl.DataFrame(RATES).with_columns(country=pl.lit("UK"), seats=pl.lit(7))

    table = polars_eda.target_rate_table(df, "survived", columns=["country", "seats"])

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 10, 100.0, 5, 0.5),
            ("country", "UK", 10, 100.0, 5, 0.5),
            ("seats", "7", 10, 100.0, 5, 0.5),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_on_a_single_row():
    # Row 0: survived 1, deck B, fare 2.0, sibsp 0, alone True.
    table = polars_eda.target_rate_table(pl.DataFrame(RATES).head(1), "survived", top_n=2, n_buckets=3)

    expected = rate_table(
        [
            ("(all rows)", "(all rows)", 1, 100.0, 1, 1.0),
            ("deck", "B", 1, 100.0, 1, 1.0),
            ("fare", "2.0", 1, 100.0, 1, 1.0),
            ("sibsp", "0", 1, 100.0, 1, 1.0),
            ("alone", "True", 1, 100.0, 1, 1.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_table_with_no_features_left_shows_only_the_all_rows_row():
    # The datetime boarded is never a feature.
    table = polars_eda.target_rate_table(pl.DataFrame(RATES).select("survived", "boarded"), "survived")

    expected = rate_table([("(all rows)", "(all rows)", 10, 100.0, 5, 0.5)])
    pd.testing.assert_frame_equal(table, expected)


# --- target_rate_by_segment --------------------------------------------------


def test_target_rate_by_segment_splits_by_a_categorical_segment():
    # Worked by hand in data/target.py. pclass 2 has no m rows and pclass 3
    # no f rows: those cells show n 0 and a missing rate.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex", columns=["pclass"])

    pd.testing.assert_frame_equal(table, by_sex_table())


def test_target_rate_by_segment_displays_feature_and_level_as_columns_and_flattened_headers(
    capsys, every_column_printed
):
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "deck", columns=["sex"], n_segments=2)

    out = capsys.readouterr().out
    assert out.strip() == by_deck_display().to_string().strip()
    assert "e+" not in out and "e-" not in out
    pd.testing.assert_frame_equal(table, by_deck_table())


def test_target_rate_by_segment_splits_by_the_buckets_of_a_numeric_segment():
    # Worked by hand in data/target.py: 2 age buckets, then (missing).
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "age", columns=["sex"], n_segments=2)

    pd.testing.assert_frame_equal(table, by_age_table())


def test_target_rate_by_segment_shows_other_and_missing_segments():
    # Worked by hand in data/target.py: A and B, then (other) and (missing).
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "deck", columns=["sex"], n_segments=2)

    pd.testing.assert_frame_equal(table, by_deck_table())


def test_target_rate_by_segment_leaves_the_segment_and_the_target_out_of_the_rows():
    # The datetime boarded is never a feature either.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex")

    features = list(table.index.get_level_values("feature").unique())
    assert features == ["(all rows)", "deck", "age", "pclass"]


def test_target_rate_by_segment_forms_rows_with_top_n_and_n_buckets_and_segments_with_n_segments():
    # Rows: deck's 2 most frequent values, then (other) and (missing); age in
    # 2 buckets, then (missing). Segments: sex's 1 most frequent value, f
    # (f and m tie on 5, f sorts first), then (other), which is m.
    # Worked from the rows of each level in data/target.py.
    table = polars_eda.target_rate_by_segment(
        pl.DataFrame(SEGMENTS), "y", "sex", columns=["deck", "age"], top_n=2, n_buckets=2, n_segments=1
    )

    expected = segment_table(
        ["(all)", "f", "(other)"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 5, 0.8, 5, 0.2),
            ("deck", "A", 3, 2 / 3, 2, 1.0, 1, 0.0),  # f rows 0 2, m row 5
            ("deck", "B", 3, 2 / 3, 1, 1.0, 2, 0.5),  # f row 9, m rows 1 6
            ("deck", "(other)", 2, 0.0, 1, 0.0, 1, 0.0),  # f row 7, m row 3
            ("deck", "(missing)", 2, 0.5, 1, 1.0, 1, 0.0),  # f row 4, m row 8
            ("age", "(4.999, 25.0]", 5, 0.6, 3, 1.0, 2, 0.0),  # f rows 0 2 4, m rows 1 3
            ("age", "(25.0, 45.0]", 4, 0.25, 1, 0.0, 3, 1 / 3),  # f row 7, m rows 5 6 8
            ("age", "(missing)", 1, 1.0, 1, 1.0, 0, float("nan")),  # f row 9
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    "segment, columns, message",
    [
        ("y", None, "Segment 'y' is the target"),
        ("cabin", None, "'cabin' is not in the DataFrame"),
        ("boarded", None, "'boarded' is not a categorical or numeric column"),
        ("sex", ["pclass", "sex"], "'sex' is the segment, so it cannot be a feature"),
    ],
)
def test_target_rate_by_segment_rejects_a_segment_it_cannot_use(segment, columns, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", segment, columns=columns)


@pytest.mark.parametrize(
    ("column", "label"),
    [("feature", "(other)"), ("feature", "(missing)"), ("segment", "(all)"), ("segment", "(other)")],
)
def test_target_rate_by_segment_raises_on_a_value_that_is_a_reserved_label(column, label):
    data = {"y": [0, 1, 1, 0], "feature": ["a", "b", "a", "b"], "segment": ["x", "x", "y", "y"]}
    data[column][2] = label

    with pytest.raises(ValueError, match=re.escape(f"Column {column!r} holds the value {label!r}")):
        polars_eda.target_rate_by_segment(pl.DataFrame(data), "y", "segment", top_n=1, n_segments=1)


def test_plot_target_rate_by_segment_raises_on_a_segment_value_all_before_drawing(shown_figures):
    df = pl.DataFrame({"y": [0, 1, 1, 0], "feature": ["a", "b", "a", "b"], "segment": ["x", "(all)", "y", "y"]})

    with pytest.raises(ValueError, match=re.escape("Column 'segment' holds the value '(all)'")):
        polars_eda.plot_target_rate_by_segment(df, "y", "segment")
    assert shown_figures == []


def test_target_rate_by_segment_rejects_a_target_that_is_not_binary():
    with pytest.raises(ValueError, match="Target 'pclass' must hold only 0/1 integers or True/False"):
        polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS), "pclass", "sex")


def test_target_rate_by_segment_on_an_empty_frame_shows_only_the_all_rows_row_and_all_column_group():
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS).head(0), "y", "sex")

    expected = segment_table(["(all)"], [("(all rows)", "(all rows)", 0, float("nan"))])
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_with_a_target_of_one_class_has_rates_of_zero():
    # Every known target becomes 0; cells with no rows keep a missing rate.
    df = pl.DataFrame(SEGMENTS).with_columns(pl.col("y") * 0)

    table = polars_eda.target_rate_by_segment(df, "y", "sex", columns=["pclass"])

    nan = float("nan")
    expected = segment_table(
        ["(all)", "f", "m"],
        [
            ("(all rows)", "(all rows)", 10, 0.0, 5, 0.0, 5, 0.0),
            ("pclass", "1", 4, 0.0, 3, 0.0, 1, 0.0),
            ("pclass", "2", 2, 0.0, 2, 0.0, 0, nan),
            ("pclass", "3", 4, 0.0, 0, nan, 4, 0.0),
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_on_an_all_missing_segment_and_feature():
    # cabin is never present (polars Null), weight a float that is always NaN.
    df = pl.DataFrame(SEGMENTS).with_columns(cabin=pl.lit(None), weight=pl.lit(float("nan")))

    table = polars_eda.target_rate_by_segment(df, "y", "cabin", columns=["weight"])

    expected = segment_table(
        ["(all)", "(missing)"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 10, 0.5),
            ("weight", "(missing)", 10, 0.5, 10, 0.5),
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_on_a_constant_segment_and_feature():
    df = pl.DataFrame(SEGMENTS).with_columns(country=pl.lit("UK"), seats=pl.lit(7))

    table = polars_eda.target_rate_by_segment(df, "y", "country", columns=["seats"])

    expected = segment_table(
        ["(all)", "UK"],
        [
            ("(all rows)", "(all rows)", 10, 0.5, 10, 0.5),
            ("seats", "7", 10, 0.5, 10, 0.5),
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_on_a_single_row():
    # Row 0: y 1, sex f, deck A, age 5.0, pclass 1.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS).head(1), "y", "sex")

    expected = segment_table(
        ["(all)", "f"],
        [
            ("(all rows)", "(all rows)", 1, 1.0, 1, 1.0),
            ("deck", "A", 1, 1.0, 1, 1.0),
            ("age", "5.0", 1, 1.0, 1, 1.0),
            ("pclass", "1", 1, 1.0, 1, 1.0),
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_shows_an_empty_bucket_of_the_segment():
    # Worked by hand in data/target.py: ties leave the middle bucket of x
    # empty. x is the only feature, so no features are left for the rows.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(EMPTY_BUCKET), "y", "x", n_segments=3)

    expected = segment_table(
        ["(all)", "(-0.001, 1.0]", "(1.0, 1.667]", "(1.667, 9.0]"],
        [("(all rows)", "(all rows)", 8, 0.5, 5, 0.6, 0, float("nan"), 3, 1 / 3)],
    )
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_with_no_features_left_shows_only_the_all_rows_row():
    # The datetime boarded is never a feature, and the segment sex is not one.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(SEGMENTS).select("y", "sex", "boarded"), "y", "sex")

    expected = segment_table(["(all)", "f", "m"], [("(all rows)", "(all rows)", 10, 0.5, 5, 0.8, 5, 0.2)])
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_with_a_true_false_target():
    # GAMES: won True False True True; hand L R R L. Split by hand, no features left.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(GAMES), "won", "hand")

    expected = segment_table(["(all)", "L", "R"], [("(all rows)", "(all rows)", 4, 0.75, 2, 1.0, 2, 0.5)])
    pd.testing.assert_frame_equal(table, expected)


def test_target_rate_by_segment_shows_negative_zero_as_zero():
    # Worked by hand in data/target.py: the segment x has one zero segment,
    # "0.0", holding the -0.0 row too; z's bucket edge reads 0.0.
    table = polars_eda.target_rate_by_segment(pl.DataFrame(NEGATIVE_ZERO), "y", "x", n_buckets=2)

    expected = segment_table(
        ["(all)", "0.0", "1.0"],
        [
            ("(all rows)", "(all rows)", 6, 0.5, 3, 2 / 3, 3, 1 / 3),
            ("z", "(-2.001, 0.0]", 4, 0.5, 3, 2 / 3, 1, 0.0),
            ("z", "(0.0, 2.0]", 2, 0.5, 0, float("nan"), 2, 0.5),
        ],
    )
    pd.testing.assert_frame_equal(table, expected)


# --- plot_target_rate_by_segment ---------------------------------------------


def test_plot_target_rate_by_segment_shows_one_heatmap_per_feature_in_column_order(shown_figures):
    # Rows are each feature's levels, columns (all) then the segments f and m.
    # The second panel of each figure is its colour bar.
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex")

    assert [figure["titles"][0] for figure in shown_figures] == ["deck", "age", "pclass"]
    assert [figure["xticklabels"][:3] for figure in shown_figures] == [["(all)", "f", "m"]] * 3
    assert shown_figures[2]["yticklabels"][:3] == ["1", "2", "3"]
    assert plt.get_fignums() == []


def test_plot_target_rate_by_segment_annotates_rate_and_n_and_leaves_cells_with_no_rows_blank(shown_figures):
    # by_sex_table in data/target.py, row by row: pclass 2 has no m rows and
    # pclass 3 no f rows, so those two cells hold no text.
    result = polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex", columns=["pclass"])

    heatmap = shown_figures[0]["panels"][0]
    assert [text.get_text() for text in heatmap.texts] == [
        "1.00\nn=4", "1.00\nn=3", "1.00\nn=1",
        "0.50\nn=2", "0.50\nn=2",
        "0.00\nn=4", "0.00\nn=4",
    ]  # fmt: skip
    assert result is None


def test_plot_target_rate_by_segment_figures_are_8_inches_wide_and_grow_with_the_levels(shown_figures):
    # deck has 5 levels, age 10 (9 values, then (missing)), pclass 3.
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex")

    widths = [figure["size"][0] for figure in shown_figures]
    deck, age, pclass = [figure["size"][1] for figure in shown_figures]
    assert widths == [8.0, 8.0, 8.0]
    assert pclass < deck < age


def test_plot_target_rate_by_segment_with_columns_draws_only_those_features_in_that_order(shown_figures):
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS), "y", "sex", columns=["pclass", "deck"])

    assert [figure["titles"][0] for figure in shown_figures] == ["pclass", "deck"]


@pytest.mark.parametrize(
    "target, segment, columns, message",
    [
        ("pclass", "sex", None, "Target 'pclass' must hold only 0/1 integers or True/False"),
        ("y", "y", None, "Segment 'y' is the target"),
        ("y", "cabin", None, "'cabin' is not in the DataFrame"),
        ("y", "boarded", None, "'boarded' is not a categorical or numeric column"),
        ("y", "sex", ["pclass", "sex"], "'sex' is the segment, so it cannot be a feature"),
        ("y", "sex", ["boarded"], "'boarded' is not a categorical or numeric feature"),
    ],
)
def test_plot_target_rate_by_segment_raises_the_errors_of_target_rate_by_segment(
    shown_figures, target, segment, columns, message
):
    with pytest.raises(ValueError, match=message):
        polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS), target, segment, columns=columns)
    assert shown_figures == []


def test_plot_target_rate_by_segment_with_no_features_prints_a_message_and_draws_nothing(capsys, shown_figures):
    # The datetime boarded is never a feature, and the segment sex is not one.
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(SEGMENTS).select("y", "sex", "boarded"), "y", "sex")

    assert capsys.readouterr().out == "No features to plot.\n"
    assert shown_figures == []


def test_plot_target_rate_by_segment_colours_levels_below_and_above_the_baseline_to_each_end_of_the_scale(
    shown_figures,
):
    # The baseline is 0.25. Level "a" (rate 0) is closer to it than level "b"
    # (rate 1), yet each gets its end of the scale: full blue and full red.
    # The cells, row by row, are a's (all), u, v, then b's.
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(LOW_BASELINE), "y", "s", columns=["f"])

    mesh = shown_figures[0]["panels"][0].collections[0]
    colours = mesh.cmap(mesh.norm(mesh.get_array().ravel()))
    vlag = sns.color_palette("vlag", as_cmap=True)
    assert colours[0] == pytest.approx(vlag(0.0))
    assert colours[3] == pytest.approx(vlag(1.0))
    assert mesh.cmap(mesh.norm(0.25)) == pytest.approx(vlag(0.5))


@pytest.mark.parametrize(
    "data", [pytest.param(NO_POSITIVES, id="no_positives"), pytest.param(ALL_POSITIVES, id="all_positives")]
)
def test_plot_target_rate_by_segment_with_a_baseline_of_0_or_1_colours_every_cell_neutral(data, shown_figures):
    # Every target is 0, or every target is 1, so every level's rate is the baseline.
    polars_eda.plot_target_rate_by_segment(pl.DataFrame(data), "y", "s")

    assert [figure["titles"][0] for figure in shown_figures] == ["f"]
    mesh = shown_figures[0]["panels"][0].collections[0]
    colours = mesh.cmap(mesh.norm(mesh.get_array().ravel()))
    vlag = sns.color_palette("vlag", as_cmap=True)
    assert all(colour == pytest.approx(vlag(0.5)) for colour in colours)


# --- rank_features -----------------------------------------------------------


def test_rank_features_scores_each_feature_on_the_levels_of_target_rate_table():
    # Cramér's V on the levels rates_table shows for the same data, (missing)
    # and (other) included; auc for the numeric features only (fare with a
    # NaN, which counts as missing, and a value below 0.5; sibsp with ties).
    # Strongest first.
    # Worked by hand in data/target.py.
    table = polars_eda.rank_features(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    pd.testing.assert_frame_equal(table, rates_ranking())


def test_rank_features_displays_the_table_rounded_to_3_decimals(capsys, every_column_printed):
    table = polars_eda.rank_features(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    assert capsys.readouterr().out.strip() == rates_ranking_display().to_string().strip()
    pd.testing.assert_frame_equal(table, rates_ranking())


def test_rank_features_counts_missing_as_a_level():
    # paid is 1.0 on the 5 rows of class 0 and missing (null or NaN) on the
    # 5 of class 1 (row 10, whose target is missing, is left out). Levels
    # 1.0 (5 rows, 0 positive) and (missing) (5, 5): chi-square
    # 4 * (2.5^2/5 + 2.5^2/5) = 10, V = sqrt(10 / 10) = 1. auc is missing:
    # no positive row has a value. iv: each level holds one class only, so
    # half a row is added to both of its counts. 1.0: 0.5/5 and 5.5/5, woe
    # ln(1/11), iv_part (0.1 - 1.1) * -ln 11 = ln 11; (missing) the other way
    # round, ln 11 too: iv 2 ln 11.
    paid = [None, 1.0, float("nan"), None, 1.0, 1.0, float("nan"), 1.0, 1.0, None, 1.0]
    df = pl.DataFrame(RATES).with_columns(paid=pl.Series(paid))

    table = polars_eda.rank_features(df, "survived", columns=["paid"])

    expected = ranking([("paid", 2, 1.0, float("nan"), 2 * math.log(11))])
    pd.testing.assert_frame_equal(table, expected)


def test_rank_features_scores_single_level_features_0_and_keeps_column_order_on_ties():
    # Each of these has one level, so scores 0 (iv too: the level holds 100%
    # of each class, woe ln 1 = 0); the order given is kept.
    # seats is 7 in both classes, all ties: auc 0.5. weight has no values: auc missing.
    df = pl.DataFrame(RATES).with_columns(
        country=pl.lit("UK"), seats=pl.lit(7), cabin=pl.lit(None), weight=pl.lit(float("nan"))
    )

    table = polars_eda.rank_features(df, "survived", columns=["seats", "country", "weight", "cabin"])

    expected = ranking(
        [
            ("seats", 1, 0.0, 0.5, 0.0),
            ("country", 1, 0.0, float("nan"), 0.0),
            ("weight", 1, 0.0, float("nan"), 0.0),
            ("cabin", 1, 0.0, float("nan"), 0.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_rank_features_puts_the_strongest_first_whatever_the_column_order():
    df = pl.DataFrame(RATES).with_columns(country=pl.lit("UK"))

    table = polars_eda.rank_features(
        df, "survived", columns=["country", "alone", "sibsp", "fare"], top_n=2, n_buckets=3
    )

    assert list(table["feature"]) == ["fare", "sibsp", "alone", "country"]


def test_rank_features_gives_an_auc_above_half_when_higher_values_go_with_the_positive_class():
    # fare negated: the buckets hold the same rows, so V is unchanged, and the
    # one pair of 20 where the positive was higher becomes the one where it
    # is lower: auc = 19/20. iv is unchanged too (see data/target.py).
    df = pl.DataFrame(RATES).with_columns(-pl.col("fare"))

    table = polars_eda.rank_features(df, "survived", columns=["fare"], n_buckets=3)

    iv = 1.2 * math.log(7) + 0.2 * math.log(2) + 0.2 * math.log(3)
    pd.testing.assert_frame_equal(table, ranking([("fare", 4, (11 / 15) ** 0.5, 0.95, iv)]))


def test_rank_features_with_a_target_of_one_class_scores_0_with_no_auc():
    df = pl.DataFrame(RATES).with_columns(pl.col("survived") * 0)

    table = polars_eda.rank_features(df, "survived", top_n=2, n_buckets=3)

    expected = ranking(
        [
            ("deck", 4, 0.0, float("nan"), 0.0),
            ("fare", 4, 0.0, float("nan"), 0.0),
            ("sibsp", 3, 0.0, float("nan"), 0.0),
            ("alone", 2, 0.0, float("nan"), 0.0),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("target", ["deck", "sibsp", "fare"])
def test_rank_features_rejects_a_target_that_is_not_binary(target):
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        polars_eda.rank_features(pl.DataFrame(RATES), target)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["deck", "cabin"], "'cabin' is not in the DataFrame"),
        ("survived", ["boarded"], "'boarded' is not a categorical or numeric feature"),
        ("survived", ["survived"], "'survived' is not a categorical or numeric feature"),
    ],
)
def test_rank_features_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.rank_features(pl.DataFrame(RATES), target, columns=columns)


def test_rank_features_on_an_empty_frame_scores_every_feature_0():
    table = polars_eda.rank_features(pl.DataFrame(RATES).head(0), "survived")

    expected = ranking([(name, 0, 0.0, float("nan"), 0.0) for name in ["deck", "fare", "sibsp", "alone"]])
    pd.testing.assert_frame_equal(table, expected)


# --- woe_table ---------------------------------------------------------------


def test_woe_table_shows_each_level_of_each_feature_on_the_levels_of_target_rate_table():
    # The levels of rates_table, (other) and (missing) included, with no
    # (all rows) row. Levels with no positive rows (deck (other), fare
    # (12.667, 18.0], sibsp 1) and with only positive rows (deck B, fare
    # (1.999, 7.333]) get half a row added to both counts for woe and
    # iv_part only. Worked by hand in data/target.py.
    table = polars_eda.woe_table(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    pd.testing.assert_frame_equal(table, rates_woe())


def test_woe_table_on_a_level_with_both_classes_follows_from_its_own_counts():
    # deck C: 3 rows, 1 positive, so 2 of the other class. 5 rows of each
    # class in all. Shares 1/5 = 0.2 and 2/5 = 0.4, with no adjustment.
    table = polars_eda.woe_table(pl.DataFrame(RATES), "survived", columns=["deck"], top_n=2)

    row = table.loc[("deck", "C")]
    assert row["pct_positive"] == pytest.approx(20.0)
    assert row["pct_other"] == pytest.approx(40.0)
    assert row["woe"] == pytest.approx(math.log(0.2 / 0.4))
    assert row["iv_part"] == pytest.approx((0.2 - 0.4) * math.log(0.2 / 0.4))


def test_woe_table_displays_feature_and_level_as_columns_rounded_to_3_decimals(capsys, every_column_printed):
    table = polars_eda.woe_table(pl.DataFrame(RATES), "survived", top_n=2, n_buckets=3)

    out = capsys.readouterr().out
    assert out.strip() == rates_woe_display().to_string().strip()
    pd.testing.assert_frame_equal(table, rates_woe())


def test_woe_table_on_a_single_level_feature_gives_woe_and_iv_part_0():
    # Every row is at the one level: 100% of each class, ln(1 / 1) = 0.
    df = pl.DataFrame(RATES).with_columns(country=pl.lit("UK"))

    table = polars_eda.woe_table(df, "survived", columns=["country"])

    pd.testing.assert_frame_equal(table, woe_rows([("country", "UK", 10, 5, 100.0, 100.0, 0.0, 0.0)]))


def test_woe_table_with_a_target_of_one_class_gives_missing_woe_and_iv_part():
    # Every known target becomes 0: no positive rows, so pct_positive is
    # 0 / 0 and woe has nothing to compare.
    df = pl.DataFrame(RATES).with_columns(pl.col("survived") * 0)

    table = polars_eda.woe_table(df, "survived", columns=["alone"])

    nan = float("nan")
    expected = woe_rows(
        [
            ("alone", "False", 5, 0, nan, 50.0, nan, nan),
            ("alone", "True", 5, 0, nan, 50.0, nan, nan),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_woe_table_gives_a_level_with_no_rows_missing_woe_and_iv_part():
    # Worked by hand in data/target.py: 4 rows of each class; the middle
    # bucket holds no rows. (-0.001, 1.0]: 3 and 2, shares 0.75 and 0.5.
    # (1.667, 9.0]: 1 and 2, shares 0.25 and 0.5.
    table = polars_eda.woe_table(pl.DataFrame(EMPTY_BUCKET), "y", n_buckets=3)

    nan = float("nan")
    expected = woe_rows(
        [
            ("x", "(-0.001, 1.0]", 5, 3, 75.0, 50.0, math.log(1.5), 0.25 * math.log(1.5)),
            ("x", "(1.0, 1.667]", 0, 0, 0.0, 0.0, nan, nan),
            ("x", "(1.667, 9.0]", 3, 1, 25.0, 50.0, math.log(0.5), 0.25 * math.log(2)),
        ]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_woe_table_on_an_empty_frame_is_empty():
    table = polars_eda.woe_table(pl.DataFrame(RATES).head(0), "survived")

    assert len(table) == 0
    assert list(table.columns) == list(woe_rows([]).columns)
    assert list(table.index.names) == ["feature", "level"]


@pytest.mark.parametrize("target", ["deck", "sibsp", "fare"])
def test_woe_table_rejects_a_target_that_is_not_binary(target):
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        polars_eda.woe_table(pl.DataFrame(RATES), target)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("died", None, "'died' is not in the DataFrame"),
        ("survived", ["deck", "cabin"], "'cabin' is not in the DataFrame"),
        ("survived", ["boarded"], "'boarded' is not a categorical or numeric feature"),
        ("survived", ["survived"], "'survived' is not a categorical or numeric feature"),
    ],
)
def test_woe_table_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.woe_table(pl.DataFrame(RATES), target, columns=columns)


# --- target_summary ----------------------------------------------------------


def test_target_summary_counts_each_class_then_the_missing_target():
    # churned is null in one row: classes 0 and 1, then (missing), each as a
    # percent of all 8 rows, returned as a pandas DataFrame.
    table = polars_eda.target_summary(pl.DataFrame(CLASSES), "churned")

    pd.testing.assert_frame_equal(table, classes_summary())


def test_target_summary_displays_class_as_a_column_then_prints_the_baseline(capsys):
    # Baseline: 2 rows of the positive class of the 7 with a known target.
    table = polars_eda.target_summary(pl.DataFrame(CLASSES), "churned")

    shown = classes_summary().reset_index().to_string()
    baseline = "Baseline target rate: 0.286 (2 rows of the positive class / 7 rows with a known target)"
    assert capsys.readouterr().out == f"{shown}\n{baseline}\n"
    pd.testing.assert_frame_equal(table, classes_summary())


def test_target_summary_with_a_target_of_one_class_gives_one_class_row_and_a_baseline(capsys):
    # Every known target is 0: 7 rows (87.5%), then the missing one (12.5%).
    df = pl.DataFrame(CLASSES).with_columns(churned=pl.Series([0, 0, 0, 0, None, 0, 0, 0]))

    table = polars_eda.target_summary(df, "churned")

    pd.testing.assert_frame_equal(table, class_table([("0", 7, 87.5), ("(missing)", 1, 12.5)]))
    baseline = "Baseline target rate: 0.000 (0 rows of the positive class / 7 rows with a known target)"
    assert capsys.readouterr().out.splitlines()[-1] == baseline


def test_target_summary_with_a_true_false_target_and_no_missing_target(capsys):
    # won is True, False, True, True: False shows as class 0, True as class 1.
    # No target is missing, so there is no (missing) row. Baseline 3 / 4.
    table = polars_eda.target_summary(pl.DataFrame(GAMES), "won")

    pd.testing.assert_frame_equal(table, class_table([("0", 1, 25.0), ("1", 3, 75.0)]))
    baseline = "Baseline target rate: 0.750 (3 rows of the positive class / 4 rows with a known target)"
    assert capsys.readouterr().out.splitlines()[-1] == baseline


def test_target_summary_on_a_single_row(capsys):
    table = polars_eda.target_summary(pl.DataFrame(CLASSES).head(1), "churned")

    pd.testing.assert_frame_equal(table, class_table([("0", 1, 100.0)]))
    baseline = "Baseline target rate: 0.000 (0 rows of the positive class / 1 rows with a known target)"
    assert capsys.readouterr().out.splitlines()[-1] == baseline


def test_target_summary_counts_nan_as_a_missing_target(capsys):
    # As in pandas, NaN is missing, as null is.
    df = pl.DataFrame(CLASSES).with_columns(churned=pl.lit(float("nan")))

    table = polars_eda.target_summary(df, "churned")

    pd.testing.assert_frame_equal(table, class_table([("(missing)", 8, 100.0)]))
    baseline = "Baseline target rate: missing, no rows with a known target."
    assert capsys.readouterr().out.splitlines()[-1] == baseline


def test_target_summary_on_an_empty_frame_gives_an_empty_table(capsys):
    table = polars_eda.target_summary(pl.DataFrame(CLASSES).head(0), "churned")

    pd.testing.assert_frame_equal(table, class_table([]))
    baseline = "Baseline target rate: missing, no rows with a known target."
    assert capsys.readouterr().out.splitlines()[-1] == baseline


@pytest.mark.parametrize(
    "target, message",
    [
        ("plan", "Target 'plan' must hold only 0/1 integers or True/False"),
        ("left", "'left' is not in the DataFrame"),
    ],
)
def test_target_summary_raises_the_target_errors_of_target_rate_table(target, message):
    with pytest.raises(ValueError, match=message):
        polars_eda.target_summary(pl.DataFrame(CLASSES), target)
