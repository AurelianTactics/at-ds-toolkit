"""Tests of the quick_models functions, called through the modelling package."""

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import modelling

from data.quick_models import (
    MANY_SLIVERS,
    SLIVER,
    SPLITS,
    many_slivers_splits,
    planted,
    planted_flag,
    planted_pair,
    splits_table,
    splits_worked_by_hand,
)

# --- best_single_splits ------------------------------------------------------


def test_best_single_splits_finds_each_numeric_feature_s_sharpest_cut():
    # calls and tenure split as worked by hand in data/quick_models.py; flat
    # holds one value, so it has no cut and comes last. plan, paperless and
    # joined are not numeric features.
    table = modelling.best_single_splits(pd.DataFrame(SPLITS), "churned")

    pd.testing.assert_frame_equal(table, splits_worked_by_hand())


def test_best_single_splits_displays_the_table_rounded_to_3_decimals(every_column_printed, capsys):
    # Rates of 1/3 show as 0.333; the plain 0..n index is shown as it is.
    df = pd.DataFrame(SPLITS).assign(churned=[1, 0, 0, 1, 0, 0, 1, 0, 0, 1, None])

    table = modelling.best_single_splits(df, "churned", columns=["tenure"])

    out = capsys.readouterr().out
    assert out.strip() == table.round(3).to_string().strip()
    assert "0.333" in out and "0.3333" not in out


def test_best_single_splits_shows_row_counts_as_whole_numbers_or_missing(every_column_printed, capsys):
    # calls is cut 4 | 4; flat has no cut, so its counts are missing.
    modelling.best_single_splits(pd.DataFrame(SPLITS), "churned", columns=["calls", "flat"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:6] == ["0", "calls", "2.5", "4", "0.0", "4"]
    assert lines[2].split()[:6] == ["1", "flat", "NaN", "<NA>", "NaN", "<NA>"]


def test_best_single_splits_shows_every_row_whatever_the_display_limits(capsys):
    # 61 rows, under limits that would show 10 rows and 5 columns; the
    # limits are the same after the call.
    limits = ("display.max_rows", 10, "display.min_rows", 4, "display.max_columns", 5)
    with pd.option_context(*limits, "display.expand_frame_repr", False):
        modelling.best_single_splits(pd.DataFrame(MANY_SLIVERS), "churned")

        out = capsys.readouterr().out
        assert out.strip() == many_slivers_splits().to_string().strip()
        assert [pd.get_option(name) for name in limits[::2]] == [10, 4, 5]


def test_best_single_splits_gives_each_side_at_least_min_rows_pct_of_the_rows():
    # Worked by hand in data/quick_models.py: with 5% a single row is cut off;
    # with 25% each side holds at least 5 of the 20 rows.
    df = pd.DataFrame(SLIVER)

    sliver = modelling.best_single_splits(df, "churned")
    quarter = modelling.best_single_splits(df, "churned", min_rows_pct=25)

    pd.testing.assert_frame_equal(sliver, splits_table([("x", 1.5, 1, 1.0, 19, 0.0, 1.0, 0)]))
    pd.testing.assert_frame_equal(quarter, splits_table([("x", 5.5, 5, 0.2, 15, 0.0, 0.2, 0)]))


def test_best_single_splits_leaves_a_feature_with_too_few_rows_uncut():
    # x is present in 3 rows, the churned one among them: 50% of 3 rows is
    # 1.5, so each side would need 2 rows, 4 in all.
    df = pd.DataFrame(SLIVER)
    df = df.assign(x=df["x"].where(df["x"] <= 3))

    table = modelling.best_single_splits(df, "churned", min_rows_pct=50)

    nan = float("nan")
    pd.testing.assert_frame_equal(table, splits_table([("x", nan, nan, nan, nan, nan, nan, 17)]))


@pytest.mark.parametrize("min_rows_pct", [0, -5, 50.5, 60, 100])
def test_best_single_splits_names_a_min_rows_pct_a_cut_cannot_have(min_rows_pct):
    # Each side holds more than 0% of the rows, and at most half of them.
    message = f"min_rows_pct must be above 0 and at most 50, not {min_rows_pct!r}"
    with pytest.raises(ValueError, match=message):
        modelling.best_single_splits(pd.DataFrame(SLIVER), "churned", min_rows_pct=min_rows_pct)


def test_best_single_splits_takes_a_min_rows_pct_of_50():
    # Each side holds 10 of the 20 rows, the churned row below the cut.
    table = modelling.best_single_splits(pd.DataFrame(SLIVER), "churned", min_rows_pct=50)

    pd.testing.assert_frame_equal(table, splits_table([("x", 10.5, 10, 0.1, 10, 0.0, 0.1, 0)]))


def test_best_single_splits_leaves_a_feature_with_no_values_uncut():
    df = pd.DataFrame(SPLITS).assign(empty=float("nan"))

    table = modelling.best_single_splits(df, "churned", columns=["empty"])

    nan = float("nan")
    pd.testing.assert_frame_equal(table, splits_table([("empty", nan, nan, nan, nan, nan, nan, 10)]))


def test_best_single_splits_keeps_dataset_order_on_ties():
    # calls_again and calls cut the same rows; on the tie they keep the
    # dataset's column order, not the order named, and so do the features
    # with no cut, last.
    df = pd.DataFrame(SPLITS)
    df = df.assign(calls_again=df["calls"], flat_again=3)

    table = modelling.best_single_splits(
        df, "churned", columns=["flat_again", "calls_again", "tenure", "flat", "calls"]
    )

    assert list(table["feature"]) == ["calls", "calls_again", "tenure", "flat", "flat_again"]


def test_best_single_splits_takes_a_true_false_target():
    churned = [True, True, True, False, True, False, False, False, False, False, None]
    df = pd.DataFrame(SPLITS).assign(churned=churned)

    table = modelling.best_single_splits(df, "churned")

    pd.testing.assert_frame_equal(table, splits_worked_by_hand())


@pytest.mark.parametrize("target", ["plan", "tenure", "calls"])
def test_best_single_splits_rejects_a_target_that_is_not_binary(target):
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        modelling.best_single_splits(pd.DataFrame(SPLITS), target)


@pytest.mark.parametrize("churned", [[0] * 10 + [None], [1] * 10 + [None], [None] * 11])
def test_best_single_splits_says_a_model_needs_both_classes(churned):
    df = pd.DataFrame(SPLITS).assign(churned=churned)

    with pytest.raises(ValueError, match="Target 'churned' has a single class: a model needs both classes"):
        modelling.best_single_splits(df, "churned")


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("left", None, "'left' is not in the DataFrame"),
        ("churned", ["tenure", "region"], "'region' is not in the DataFrame"),
        ("churned", ["plan"], "'plan' is not a numeric feature"),
        ("churned", ["paperless"], "'paperless' is not a numeric feature"),
        ("churned", ["joined"], "'joined' is not a numeric feature"),
        ("churned", ["churned"], "'churned' is not a numeric feature"),
    ],
)
def test_best_single_splits_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        modelling.best_single_splits(pd.DataFrame(SPLITS), target, columns=columns)


def test_best_single_splits_leaves_a_feature_present_in_one_class_only_uncut():
    # survey is present only in the 4 churned rows: they hold one class, so
    # no cut separates anything. The 6 other known rows are missing.
    survey = [5, 4, 3, None, 2, None, None, None, None, None, 1]
    df = pd.DataFrame(SPLITS).assign(survey=survey)

    table = modelling.best_single_splits(df, "churned", columns=["survey"])

    nan = float("nan")
    pd.testing.assert_frame_equal(table, splits_table([("survey", nan, nan, nan, nan, nan, nan, 6)]))


# --- quick_importance --------------------------------------------------------


def test_quick_importance_puts_the_planted_feature_first_and_above_random_noise():
    table = modelling.quick_importance(pd.DataFrame(planted()), "churned")

    features = list(table["feature"])
    assert features[0] == "calls"
    assert features.index("calls") < features.index("(random noise)")
    assert table.loc[0, "auc_drop"] > 0.1


def test_quick_importance_prints_the_held_out_auc_and_the_rows_behind_it(capsys):
    # 20 rows with a missing target are left out; 30% of the other 600 are
    # held out, each class keeping its share.
    missing = pd.DataFrame({"churned": [None] * 20, "calls": 0.0})
    df = pd.concat([pd.DataFrame(planted()), missing], ignore_index=True)

    modelling.quick_importance(df, "churned")

    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line.startswith("AUC on the held-out rows: 0.")
    assert first_line.endswith("(fitted on 420 rows, scored on 180 held-out rows)")


def test_quick_importance_does_not_warn_of_leakage_below_0_95(capsys):
    modelling.quick_importance(pd.DataFrame(planted()), "churned")

    assert "leakage" not in capsys.readouterr().out


def test_quick_importance_warns_of_leakage_when_a_feature_holds_the_target(capsys):
    df = pd.DataFrame(planted())
    df = df.assign(answer=df["churned"])

    table = modelling.quick_importance(df, "churned")

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("AUC on the held-out rows: 1.000")
    assert lines[1] == (
        "An AUC of 0.95 or above is rarely real: a feature may hold the target's answer. "
        "Check the top features for leakage."
    )
    assert table.loc[0, "feature"] == "answer"


def test_quick_importance_keeps_dataset_order_on_ties_with_random_noise_last():
    # With the answer in the model, shuffling any other feature leaves the
    # held-out AUC at 1, so every other drop is exactly 0: they keep the
    # dataset's column order, not the order named, with (random noise) last.
    df = pd.DataFrame(planted())
    df = df.assign(answer=df["churned"])

    table = modelling.quick_importance(df, "churned", columns=["spend", "answer", "tenure", "plan"])

    assert list(table["feature"]) == ["answer", "tenure", "plan", "spend", "(random noise)"]
    assert list(table["auc_drop"].iloc[1:]) == [0.0] * 4


@pytest.mark.parametrize("method", ["rf", "boosted"])
def test_quick_importance_gives_the_same_table_on_a_second_run(method):
    df = pd.DataFrame(planted())

    first = modelling.quick_importance(df, "churned", method=method)
    second = modelling.quick_importance(df, "churned", method=method)

    pd.testing.assert_frame_equal(first, second)


def test_quick_importance_gives_another_table_with_another_seed():
    df = pd.DataFrame(planted())

    first = modelling.quick_importance(df, "churned")
    second = modelling.quick_importance(df, "churned", seed=1)

    assert not first.equals(second)


def test_quick_importance_with_boosted_trees_also_puts_the_planted_feature_first():
    table = modelling.quick_importance(pd.DataFrame(planted()), "churned", method="boosted")

    features = list(table["feature"])
    assert features[0] == "calls"
    assert features.index("calls") < features.index("(random noise)")


def test_quick_importance_returns_one_row_per_feature_and_random_noise():
    # joined is a date, so never a feature; the 0..n index is plain.
    table = modelling.quick_importance(pd.DataFrame(planted()), "churned")

    assert list(table.columns) == ["feature", "auc_drop", "auc_drop_std"]
    assert set(table["feature"]) == {"tenure", "calls", "plan", "spend", "(random noise)"}
    assert table.index.equals(pd.RangeIndex(5))
    assert list(table.dtypes) == ["object", "float64", "float64"]


def test_quick_importance_finds_a_planted_categorical_feature_with_missing_values():
    # churned is 1 for plans plan_00 to plan_04; plan is missing in about 1
    # row in 10, and so is calls, now noise. Of plan's 15 levels, the 10
    # most frequent are kept and the rest become (other).
    df = pd.DataFrame(planted())
    in_first_five = df["plan"].isin([f"plan_{i:02d}" for i in range(5)])
    calls = df["calls"].where(df.index % 10 != 0)
    df = df.assign(churned=in_first_five.astype(int), calls=calls)

    table = modelling.quick_importance(df, "churned")

    assert table.loc[0, "feature"] == "plan"
    assert table.loc[0, "auc_drop"] > 0.1


def test_quick_importance_keeps_values_python_takes_as_equal_in_separate_levels():
    table = modelling.quick_importance(planted_flag(), "churned")

    assert table.loc[0, "feature"] == "plan"
    assert table.loc[0, "auc_drop"] > 0.1


def test_quick_importance_uses_only_the_named_columns():
    table = modelling.quick_importance(pd.DataFrame(planted()), "churned", columns=["plan", "calls"])

    assert set(table["feature"]) == {"plan", "calls", "(random noise)"}


def test_quick_importance_takes_a_true_false_target():
    df = pd.DataFrame(planted())
    true_false = df.assign(churned=df["churned"].astype(bool))

    table = modelling.quick_importance(true_false, "churned")

    pd.testing.assert_frame_equal(table, modelling.quick_importance(df, "churned"))


def test_quick_importance_displays_the_table_rounded_to_3_decimals(capsys, every_column_printed):
    table = modelling.quick_importance(pd.DataFrame(planted()), "churned")

    out = capsys.readouterr().out
    assert table.round(3).to_string() in out


def test_quick_importance_rejects_a_feature_named_random_noise():
    # Such as one left over from an earlier run's table; it would be overwritten.
    df = pd.DataFrame(planted())
    df = df.assign(**{"(random noise)": df["calls"]})

    with pytest.raises(ValueError, match=r"Feature '\(random noise\)' clashes with the generated noise feature"):
        modelling.quick_importance(df, "churned")


def test_quick_importance_takes_data_with_a_random_noise_column_left_out_of_the_features():
    df = pd.DataFrame(planted())
    df = df.assign(**{"(random noise)": df["calls"]})

    table = modelling.quick_importance(df, "churned", columns=["plan", "calls"])

    assert set(table["feature"]) == {"plan", "calls", "(random noise)"}


def test_quick_importance_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="Method 'forest' is not one of 'rf' or 'boosted'"):
        modelling.quick_importance(pd.DataFrame(planted()), "churned", method="forest")


@pytest.mark.parametrize("target", ["plan", "tenure"])
def test_quick_importance_rejects_a_target_that_is_not_binary(target):
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        modelling.quick_importance(pd.DataFrame(planted()), target)


@pytest.mark.parametrize("churned", [0, 1, None])
def test_quick_importance_says_a_model_needs_both_classes(churned):
    df = pd.DataFrame(planted()).assign(churned=churned)

    with pytest.raises(ValueError, match="Target 'churned' has a single class: a model needs both classes"):
        modelling.quick_importance(df, "churned")


# Too few rows to put a row of each class among both the fitting rows and
# the held-out rows: n_positive rows are churned, and test_pct are held out.
# - 1 churned row cannot be on both sides.
# - 2 churned rows of 600 with 1% held out: the 6 held-out rows are all 0.
# - 0.1% of 600 rows is 1 held-out row, too few for both classes.
TOO_FEW_ROWS = pytest.mark.parametrize("n_positive, test_pct", [(1, 30), (2, 1), (300, 0.1)])
TOO_FEW_ROWS_MESSAGE = (
    "Target 'churned' has too few rows to put both classes among both the fitting rows and the held-out rows"
)


@TOO_FEW_ROWS
def test_quick_importance_says_when_there_are_too_few_rows_to_hold_out(n_positive, test_pct):
    df = pd.DataFrame(planted())
    df = df.assign(churned=[1] * n_positive + [0] * (len(df) - n_positive))

    with pytest.raises(ValueError, match=TOO_FEW_ROWS_MESSAGE):
        modelling.quick_importance(df, "churned", test_pct=test_pct)


# A test_pct that holds out no rows, every row, or a negative share.
OUT_OF_RANGE_TEST_PCT = pytest.mark.parametrize("test_pct", [0, 100, -5])


@OUT_OF_RANGE_TEST_PCT
def test_quick_importance_names_a_test_pct_that_cannot_hold_out_rows(test_pct):
    message = f"test_pct must be above 0 and below 100, not {test_pct!r}"
    with pytest.raises(ValueError, match=message):
        modelling.quick_importance(pd.DataFrame(planted()), "churned", test_pct=test_pct)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("left", None, "'left' is not in the DataFrame"),
        ("churned", ["calls", "region"], "'region' is not in the DataFrame"),
        ("churned", ["joined"], "'joined' is not a categorical or numeric feature"),
        ("churned", ["churned"], "'churned' is not a categorical or numeric feature"),
    ],
)
def test_quick_importance_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        modelling.quick_importance(pd.DataFrame(planted()), target, columns=columns)


# --- top_feature_pairs -------------------------------------------------------


def test_top_feature_pairs_puts_a_pair_that_predicts_only_together_first():
    # colour and size say almost nothing alone and a lot together.
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned")

    first = table.iloc[0]
    assert {first["feature_a"], first["feature_b"]} == {"colour", "size"}
    assert first["auc"] > 0.8
    assert first["auc_a"] < 0.6 and first["auc_b"] < 0.6
    assert first["auc_gain"] > 0.2


def test_top_feature_pairs_gain_is_the_pair_s_auc_minus_the_better_feature_alone():
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned")

    for row in table.itertuples():
        assert row.auc_gain == row.auc - max(row.auc_a, row.auc_b)


def test_top_feature_pairs_pairs_every_feature_but_the_target_and_dates():
    # noise, colour, shape and size: 6 pairs, each in column order; joined is a date.
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned")

    pairs = sorted(zip(table["feature_a"], table["feature_b"]))
    assert pairs == [
        ("colour", "shape"),
        ("colour", "size"),
        ("noise", "colour"),
        ("noise", "shape"),
        ("noise", "size"),
        ("shape", "size"),
    ]
    assert list(table.columns) == ["feature_a", "feature_b", "auc", "auc_a", "auc_b", "auc_gain"]
    assert table["auc_gain"].is_monotonic_decreasing
    assert list(table.index) == list(range(6))


def test_top_feature_pairs_keeps_values_python_takes_as_equal_in_separate_levels():
    # plan alone, as three levels, predicts churned all but perfectly.
    table = modelling.top_feature_pairs(planted_flag(), "churned", columns=["calls", "plan"])

    assert list(table[["feature_a", "feature_b"]].iloc[0]) == ["calls", "plan"]
    assert table.loc[0, "auc_b"] > 0.95


def test_top_feature_pairs_keeps_the_top_n_pairs():
    df = pd.DataFrame(planted_pair())

    every_pair = modelling.top_feature_pairs(df, "churned")
    top_two = modelling.top_feature_pairs(df, "churned", top_n=2)

    pd.testing.assert_frame_equal(top_two, every_pair.head(2))


def test_top_feature_pairs_gives_the_same_table_for_the_same_seed():
    df = pd.DataFrame(planted_pair())

    first = modelling.top_feature_pairs(df, "churned")
    second = modelling.top_feature_pairs(df, "churned")

    pd.testing.assert_frame_equal(first, second)


def test_top_feature_pairs_prints_the_trees_fitted_and_the_rows_fitted_and_scored(every_column_printed, capsys):
    # 4 features alone and 6 pairs; 30% of the 1,000 rows are held out.
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned")

    out = capsys.readouterr().out
    first_line, shown = out.split("\n", 1)
    assert first_line == "Fitted 10 trees on 700 rows and scored them on 300 held-out rows."
    assert shown.strip() == table.round(3).to_string().strip()


def test_top_feature_pairs_holds_out_test_pct_of_the_rows(capsys):
    modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned", test_pct=20)

    assert "on 800 rows and scored them on 200 held-out rows." in capsys.readouterr().out


def test_top_feature_pairs_pairs_only_the_max_features_best_alone(capsys):
    # strong and stronger each carry the target alone; the four others barely.
    df = pd.DataFrame(planted_pair())
    noise = np.random.default_rng(1).normal(size=(2, len(df)))
    df = df.assign(strong=df["churned"] + noise[0], stronger=df["churned"] + noise[1] / 2)

    table = modelling.top_feature_pairs(df, "churned", max_features=2)

    out = capsys.readouterr().out
    assert "4 of 6 features were left out of the pairs: only the 2 with the highest AUC alone were paired." in out
    assert "Fitted 7 trees" in out
    assert list(zip(table["feature_a"], table["feature_b"])) == [("strong", "stronger")]


def test_top_feature_pairs_scans_every_pair_at_max_features(capsys):
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned", max_features=4)

    assert "left out" not in capsys.readouterr().out
    assert len(table) == 6


def test_top_feature_pairs_puts_named_columns_in_dataset_order():
    # colour comes before size in the dataset, whatever the order named.
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned", columns=["size", "colour"])

    assert list(zip(table["feature_a"], table["feature_b"])) == [("colour", "size")]


def test_top_feature_pairs_keeps_dataset_order_on_ties():
    # noise_2 and noise_3 are constant: no tree splits on them, so every pair
    # of noise_1, noise_2 and noise_3 gains exactly 0 over noise_1 alone.
    df = pd.DataFrame(planted_pair())
    df = df.assign(noise_1=df["noise"], noise_2=1.0, noise_3=1.0)

    table = modelling.top_feature_pairs(df, "churned", columns=["noise_3", "noise_1", "noise_2"])

    pairs = list(zip(table["feature_a"], table["feature_b"]))
    assert pairs == [("noise_1", "noise_2"), ("noise_1", "noise_3"), ("noise_2", "noise_3")]
    assert list(table["auc_gain"]) == [0.0] * 3


def test_top_feature_pairs_handles_missing_values_and_many_levels():
    # Missing sizes are left to the tree, and missing shapes are a level; a
    # shape with more levels than n_levels gains (other). No row is dropped.
    df = pd.DataFrame(planted_pair()).astype({"size": "float64", "shape": "object"})
    df.loc[::10, ["size", "shape"]] = None
    df.loc[1::10, "shape"] = [f"shape {i}" for i in range(len(df.loc[1::10]))]

    table = modelling.top_feature_pairs(df, "churned", columns=["colour", "size", "shape"], n_levels=2)

    assert len(table) == 3
    assert table["auc"].notna().all()
    assert table.iloc[0][["feature_a", "feature_b"]].tolist() == ["colour", "size"]


@pytest.mark.parametrize("columns", [["size"], []])
def test_top_feature_pairs_gives_an_empty_table_for_fewer_than_two_features(columns):
    table = modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned", columns=columns)

    assert table.empty
    assert list(table.columns) == ["feature_a", "feature_b", "auc", "auc_a", "auc_b", "auc_gain"]


def test_top_feature_pairs_takes_a_true_false_target_with_missing_values(capsys):
    df = pd.DataFrame(planted_pair())
    churned = df["churned"].astype(bool).astype(object)
    churned[:100] = None
    df = df.assign(churned=churned)

    table = modelling.top_feature_pairs(df, "churned")

    assert "on 630 rows and scored them on 270 held-out rows." in capsys.readouterr().out
    assert table.iloc[0][["feature_a", "feature_b"]].tolist() == ["colour", "size"]


@pytest.mark.parametrize("target", ["colour", "size"])
def test_top_feature_pairs_rejects_a_target_that_is_not_binary(target):
    with pytest.raises(ValueError, match=f"Target '{target}' must hold only 0/1 integers or True/False"):
        modelling.top_feature_pairs(pd.DataFrame(planted_pair()), target)


def test_top_feature_pairs_says_a_model_needs_both_classes():
    df = pd.DataFrame(planted_pair()).assign(churned=1)

    with pytest.raises(ValueError, match="Target 'churned' has a single class: a model needs both classes"):
        modelling.top_feature_pairs(df, "churned")


@TOO_FEW_ROWS
def test_top_feature_pairs_says_when_there_are_too_few_rows_to_hold_out(n_positive, test_pct):
    df = pd.DataFrame(planted_pair()).head(600)
    df = df.assign(churned=[1] * n_positive + [0] * (len(df) - n_positive))

    with pytest.raises(ValueError, match=TOO_FEW_ROWS_MESSAGE):
        modelling.top_feature_pairs(df, "churned", test_pct=test_pct)


@OUT_OF_RANGE_TEST_PCT
def test_top_feature_pairs_names_a_test_pct_that_cannot_hold_out_rows(test_pct):
    message = f"test_pct must be above 0 and below 100, not {test_pct!r}"
    with pytest.raises(ValueError, match=message):
        modelling.top_feature_pairs(pd.DataFrame(planted_pair()), "churned", test_pct=test_pct)


@pytest.mark.parametrize(
    "target, columns, message",
    [
        ("left", None, "'left' is not in the DataFrame"),
        ("churned", ["size", "region"], "'region' is not in the DataFrame"),
        ("churned", ["size", "joined"], "'joined' is not a categorical or numeric feature"),
        ("churned", ["size", "churned"], "'churned' is not a categorical or numeric feature"),
    ],
)
def test_top_feature_pairs_names_a_column_it_cannot_use(target, columns, message):
    with pytest.raises(ValueError, match=message):
        modelling.top_feature_pairs(pd.DataFrame(planted_pair()), target, columns=columns)
