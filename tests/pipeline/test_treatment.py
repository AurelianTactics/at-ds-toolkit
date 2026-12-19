"""Each treatment step learns its values from the training rows and applies them to any rows: categories and woe."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.eda import pandas_eda
from at_ds_toolkit.pipeline.treatment import apply_treatment, learn_treatment, one_hot_column_name

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT
from data.pipeline_treatment import (
    CATEGORIES,
    IMPUTE,
    IMPUTED_INCOME,
    NUMERIC_OTHER_ROWS,
    NUMERIC_TRAINING,
    ONE_HOT_OTHER_ROWS,
    ONE_HOT_TOP_2,
    OTHER_ROWS,
    SCALE,
    SCALED_INCOME,
    SCALED_TENURE_MONTHS,
    TRAINING,
)
from data.pipeline_woe import (
    CONTRACT_IV,
    CONTRACT_WOE,
    OTHER_ROWS_WOE,
    OWNER_EDGES,
    OWNER_EDGES_WOE,
    TENURE_EDGES,
    TENURE_IV,
    TENURE_WOE,
    WOE_DEFAULT_SETTINGS,
    WOE_SETTINGS,
)
from data.pipeline_woe import OTHER_ROWS as WOE_OTHER_ROWS
from data.pipeline_woe import TARGET as WOE_TARGET
from data.pipeline_woe import TRAINING as WOE_TRAINING


def test_learn_categories_learns_each_categorical_features_levels_most_frequent_first():
    assert pipeline.learn_categories(pd.DataFrame(TRAINING)) == CATEGORIES


def test_learn_categories_returns_values_that_survive_json():
    learned = pipeline.learn_categories(pd.DataFrame(TRAINING))

    assert json.loads(json.dumps(learned)) == CATEGORIES


def test_apply_categories_makes_each_learned_feature_a_category_of_the_learned_levels_text_then_other():
    treated = pipeline.apply_categories(pd.DataFrame(TRAINING), CATEGORIES)

    for name, levels in CATEGORIES.items():
        assert treated[name].cat.categories.tolist() == [*(str(level) for level in levels), "(other)"]
    assert treated["contract_type"].tolist()[:6] == TRAINING["contract_type"][:6]
    assert pd.isna(treated["contract_type"].iloc[6])


def test_apply_categories_makes_a_level_the_training_rows_never_had_other_and_leaves_a_missing_value_missing():
    treated = pipeline.apply_categories(pd.DataFrame(OTHER_ROWS), CATEGORIES)

    assert treated["contract_type"].tolist() == ["yearly", "(other)", np.nan]
    assert treated["plan"].tolist() == ["(other)", "a", "c"]
    assert treated["plan"].cat.categories.tolist() == ["c", "a", "b", "(other)"]
    assert treated["autopay"].tolist() == ["False", "True", "True"]


def test_apply_categories_gives_every_category_as_text_which_the_snowflake_model_registry_needs():
    # The registry takes a category column only when its categories are text: a boolean feature's True failed.
    rows = pd.DataFrame({"autopay": [True, False, None], "seats": pd.Series([1, 2, 2], dtype="category")})

    treated = pipeline.apply_categories(rows, {"autopay": [True, False], "seats": [2, 1]})

    assert treated["autopay"].cat.categories.tolist() == ["True", "False", "(other)"]
    assert treated["seats"].cat.categories.tolist() == ["2", "1", "(other)"]
    assert treated["autopay"].tolist()[:2] == ["True", "False"] and pd.isna(treated["autopay"].iloc[2])
    assert treated["seats"].tolist() == ["1", "2", "2"]


def test_learn_categories_says_two_levels_of_a_feature_have_the_same_text():
    # The category of each level is its text, so 1 and "1" would be one category.
    training = pd.DataFrame({"plan": [1, "1", 1, "1", "2"]})

    message = r"^Feature 'plan' has two levels whose text is the same, so the categories step cannot make a category of each\.$"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_categories(training)


def test_learn_categories_says_a_value_that_is_a_label_of_the_level_rules_cannot_be_a_level():
    training = pd.DataFrame({"plan": ["a", "(other)", "a"]})

    with pytest.raises(ValueError, match=r"'plan'.*'\(other\)'"):
        pipeline.learn_categories(training)


def test_apply_categories_leaves_the_numeric_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(OTHER_ROWS)

    treated = pipeline.apply_categories(rows, CATEGORIES)

    assert treated["tenure_months"].tolist() == [9, 10, 11]
    pd.testing.assert_frame_equal(rows, pd.DataFrame(OTHER_ROWS))


# --- impute ------------------------------------------------------------------


def test_learn_impute_learns_each_numeric_features_median_in_the_training_rows():
    assert pipeline.learn_impute(pd.DataFrame(NUMERIC_TRAINING)) == IMPUTE


def test_learn_impute_returns_values_that_survive_json():
    learned = pipeline.learn_impute(pd.DataFrame(NUMERIC_TRAINING))

    assert json.loads(json.dumps(learned)) == IMPUTE


def test_apply_impute_fills_each_missing_value_with_the_learned_median():
    treated = pipeline.apply_impute(pd.DataFrame(NUMERIC_OTHER_ROWS), IMPUTE)

    assert treated["income"].tolist() == IMPUTED_INCOME
    assert treated["tenure_months"].tolist() == [5, 2, 0]


def test_apply_impute_leaves_the_other_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(NUMERIC_OTHER_ROWS)

    treated = pipeline.apply_impute(rows, IMPUTE)

    pd.testing.assert_frame_equal(treated[["plan", "autopay"]], rows[["plan", "autopay"]])
    pd.testing.assert_frame_equal(rows, pd.DataFrame(NUMERIC_OTHER_ROWS))


# --- scale -------------------------------------------------------------------


def test_learn_scale_learns_each_numeric_features_mean_and_standard_deviation_in_the_training_rows():
    assert pipeline.learn_scale(pd.DataFrame(NUMERIC_TRAINING), one_hot_columns=[]) == SCALE


def test_learn_scale_returns_values_that_survive_json():
    learned = pipeline.learn_scale(pd.DataFrame(NUMERIC_TRAINING), one_hot_columns=[])

    assert json.loads(json.dumps(learned)) == SCALE


def test_learn_scale_says_a_feature_with_one_value_in_the_training_rows_cannot_be_scaled():
    training = pd.DataFrame(NUMERIC_TRAINING).assign(tenure_months=4)

    message = r"^Feature 'tenure_months' has one value in the training rows, or none, so the scale step cannot"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_scale(training, one_hot_columns=[])


def test_apply_scale_standardises_each_learned_feature_with_its_learned_mean_and_standard_deviation():
    treated = pipeline.apply_scale(pd.DataFrame(NUMERIC_OTHER_ROWS), SCALE)

    assert treated["income"].tolist()[1:] == SCALED_INCOME[1:]
    assert pd.isna(treated["income"].iloc[0])
    assert treated["tenure_months"].tolist() == SCALED_TENURE_MONTHS


def test_apply_scale_leaves_the_other_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(NUMERIC_OTHER_ROWS)

    treated = pipeline.apply_scale(rows, SCALE)

    pd.testing.assert_frame_equal(treated[["plan", "autopay"]], rows[["plan", "autopay"]])
    pd.testing.assert_frame_equal(rows, pd.DataFrame(NUMERIC_OTHER_ROWS))


# --- one_hot -----------------------------------------------------------------


def test_learn_one_hot_learns_each_categorical_features_top_levels_in_the_training_rows():
    assert pipeline.learn_one_hot(pd.DataFrame(TRAINING), top_n=2) == ONE_HOT_TOP_2


def test_learn_one_hot_learns_every_level_when_top_n_is_above_their_count():
    assert pipeline.learn_one_hot(pd.DataFrame(TRAINING), top_n=10) == CATEGORIES


def test_learn_one_hot_returns_values_that_survive_json():
    learned = pipeline.learn_one_hot(pd.DataFrame(TRAINING), top_n=2)

    assert json.loads(json.dumps(learned)) == ONE_HOT_TOP_2


def test_apply_one_hot_turns_each_learned_feature_into_0_1_columns_for_its_top_levels_other_and_missing():
    treated = pipeline.apply_one_hot(pd.DataFrame(OTHER_ROWS), ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(treated, pd.DataFrame(ONE_HOT_OTHER_ROWS))


def test_apply_one_hot_gives_the_same_columns_to_rows_that_hold_only_some_levels():
    rows = pd.DataFrame(OTHER_ROWS).iloc[[0]]

    treated = pipeline.apply_one_hot(rows, ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(treated, pd.DataFrame(ONE_HOT_OTHER_ROWS).iloc[[0]])


def test_apply_one_hot_leaves_the_rows_given_as_they_were():
    rows = pd.DataFrame(OTHER_ROWS)

    pipeline.apply_one_hot(rows, ONE_HOT_TOP_2)

    pd.testing.assert_frame_equal(rows, pd.DataFrame(OTHER_ROWS))


def test_a_one_hot_column_is_named_by_its_feature_and_its_level_made_a_plain_name():
    assert one_hot_column_name("plan", "basic") == "plan_basic"
    assert one_hot_column_name("tenure_band", "1-2 Years") == "tenure_band_1_2_years"
    assert one_hot_column_name("autopay", True) == "autopay_true"
    assert one_hot_column_name("discount", 0.5) == "discount_0_5"


def test_the_other_and_missing_columns_have_two_underscores_so_a_level_named_other_keeps_its_own():
    assert one_hot_column_name("plan", "(other)") == "plan__other"
    assert one_hot_column_name("plan", "(missing)") == "plan__missing"
    assert one_hot_column_name("plan", "Other") == "plan_other"


def test_every_one_hot_column_is_a_name_the_snowflake_model_registry_takes_as_a_feature():
    # The registry's pattern for a plain name; plan=basic, the first name tried, failed it.
    plain_name = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
    levels = ["basic", "1-2 Years", "a/b (c)", "café", "", " ", True, 3, 0.5, "(other)", "(missing)"]

    columns = [one_hot_column_name("plan", level) for level in levels]
    assert [column for column in columns if not plain_name.match(column)] == []


def test_learn_one_hot_says_two_top_levels_of_a_feature_have_the_same_text():
    training = pd.DataFrame({"plan": [1, "1", 1, "1", "2"]})

    message = (
        r"^The one_hot step would give two columns the same name, with case ignored: "
        r"a level of 'plan' and a level of 'plan'\.$"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.learn_one_hot(training, top_n=10)


def test_learn_one_hot_says_two_top_levels_of_a_feature_differ_only_in_case():
    # Snowflake reads a plain name in upper case, so plan_Basic and plan_basic would be one column there.
    training = pd.DataFrame({"plan": ["Basic", "basic", "Basic", "basic", "pro"]})

    message = (
        r"^The one_hot step would give two columns the same name, with case ignored: "
        r"a level of 'plan' and a level of 'plan'\.$"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.learn_one_hot(training, top_n=10)


def test_learn_one_hot_says_a_one_hot_column_would_take_the_name_of_another_column():
    training = pd.DataFrame({"plan": ["basic", "basic", "pro"], "plan_basic": [1.0, 2.0, 3.0]})

    message = (
        r"^The one_hot step would give two columns the same name, with case ignored: "
        r"a level of 'plan' and the column 'plan_basic'\.$"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.learn_one_hot(training, top_n=10)


def test_learn_one_hot_says_a_label_column_would_take_the_name_of_another_column():
    training = pd.DataFrame({"plan": ["basic", "basic", None], "plan__missing": [1.0, 2.0, 3.0]})

    message = (
        r"^The one_hot step would give two columns the same name, with case ignored: "
        r"the label \(missing\) of 'plan' and the column 'plan__missing'\.$"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.learn_one_hot(training, top_n=10)


def test_learn_one_hot_says_the_one_hot_columns_of_two_features_would_take_the_same_name():
    training = pd.DataFrame({"a_b": ["c", "c", "d"], "a": ["b_c", "b_c", "e"]})

    message = (
        r"^The one_hot step would give two columns the same name, with case ignored: "
        r"a level of 'a_b' and a level of 'a'\.$"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.learn_one_hot(training, top_n=10)


# --- scale after one_hot -----------------------------------------------------

# With top_n 10 every level of TRAINING is a top level, so each feature's (other) and (missing) columns are 0 in every
# training row: they have no spread, and the scale step must leave them alone.
ONE_HOT_TOP_10 = {"one_hot": {"top_n": 10}}

# tenure_months of TRAINING is 1 to 7: mean 4; squared distances 9, 4, 1, 0, 1, 4, 9 sum to 28, and sqrt(28 / 7) = 2.
TENURE_SCALE = {"tenure_months": {"mean": 4.0, "std": 2.0}}


def learned_treatment(training: pd.DataFrame, steps: list[str]) -> list[dict]:
    """The treatment steps learned from training with one_hot's top_n 10; no step listed here reads the target."""
    return learn_treatment(training, steps, pd.Series(0, index=training.index), ONE_HOT_TOP_10)


def test_scale_after_one_hot_learns_only_the_numeric_features_not_the_one_hot_columns():
    learned_steps = learned_treatment(pd.DataFrame(TRAINING), ["one_hot", "scale"])

    assert learned_steps[1] == {"step": "scale", "learned": TENURE_SCALE}


def test_scale_after_one_hot_leaves_every_one_hot_column_0_1_in_every_row_set():
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")
    features = df[["contract_type", "tenure_months"]].copy()
    # The validation and test rows also hold a level the training rows never had and missing values, so their (other)
    # and (missing) columns hold 1s where the training rows' are all 0.
    held_out = row_sets != "training"
    features.loc[held_out & (df.index % 5 == 0), "contract_type"] = "lifetime"
    features.loc[held_out & (df.index % 5 == 1), "contract_type"] = None
    learned_steps = learned_treatment(features[row_sets == "training"], ["one_hot", "scale"])

    for row_set in ["training", "validation", "test"]:
        one_hot = apply_treatment(features[row_sets == row_set], learned_steps).drop(columns="tenure_months")
        assert sorted(one_hot.columns) == [
            "contract_type__missing",
            "contract_type__other",
            "contract_type_monthly",
            "contract_type_two_year",
            "contract_type_yearly",
        ]
        assert one_hot.isin([0, 1]).all().all(), row_set
        assert (one_hot.sum(axis=1) == 1).all(), row_set


def test_scale_after_one_hot_standardises_the_numeric_features():
    learned_steps = learned_treatment(pd.DataFrame(TRAINING), ["one_hot", "scale"])

    treated = apply_treatment(pd.DataFrame(OTHER_ROWS), learned_steps)

    assert treated["tenure_months"].tolist() == [(9 - 4.0) / 2.0, (10 - 4.0) / 2.0, (11 - 4.0) / 2.0]


def test_scale_before_or_after_one_hot_gives_the_same_treated_rows():
    scale_first = learned_treatment(pd.DataFrame(TRAINING), ["scale", "one_hot"])
    one_hot_first = learned_treatment(pd.DataFrame(TRAINING), ["one_hot", "scale"])

    for rows in [TRAINING, OTHER_ROWS]:
        pd.testing.assert_frame_equal(
            apply_treatment(pd.DataFrame(rows), one_hot_first), apply_treatment(pd.DataFrame(rows), scale_first)
        )


def test_scale_after_one_hot_says_a_numeric_feature_with_one_value_in_the_training_rows_cannot_be_scaled():
    training = pd.DataFrame(TRAINING).assign(tenure_months=4)

    message = r"^Feature 'tenure_months' has one value in the training rows, or none, so the scale step cannot"
    with pytest.raises(ValueError, match=message):
        learned_treatment(training, ["one_hot", "scale"])


# --- woe ---------------------------------------------------------------------


def woe_training() -> tuple[pd.DataFrame, pd.Series]:
    """The woe step's hand-built training rows, and their target."""
    return pd.DataFrame(WOE_TRAINING), pd.Series(WOE_TARGET, name="churned")


def test_learn_woe_learns_each_features_woe_at_each_level_and_its_iv():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    assert list(learned) == ["contract_type", "tenure_months"]
    assert learned["contract_type"]["woe"] == pytest.approx(CONTRACT_WOE)
    assert list(learned["contract_type"]["woe"]) == list(CONTRACT_WOE)
    assert learned["contract_type"]["iv"] == pytest.approx(CONTRACT_IV, abs=1e-6)
    assert learned["tenure_months"]["woe"] == pytest.approx(TENURE_WOE)
    assert list(learned["tenure_months"]["woe"]) == list(TENURE_WOE)
    assert learned["tenure_months"]["iv"] == pytest.approx(TENURE_IV, abs=1e-6)


def test_learn_woe_learns_the_woe_that_woe_table_shows_on_the_training_rows():
    training, target = woe_training()

    learned = pipeline.learn_woe(training, target, **WOE_SETTINGS)

    table = pandas_eda.woe_table(training.assign(churned=target), "churned", top_n=2, n_buckets=2)
    for name in ["contract_type", "tenure_months"]:
        assert learned[name]["woe"] == table.loc[name, "woe"].to_dict()
        assert learned[name]["iv"] == table.loc[name, "iv_part"].sum()


def test_learn_woe_learns_the_levels_by_the_level_rules():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    assert learned["contract_type"]["levels"] == {"rule": "categorical", "top": ["monthly", "yearly"]}
    assert learned["tenure_months"]["levels"] == {"rule": "buckets", "edges": TENURE_EDGES}


def test_learn_woe_with_the_default_ten_top_levels_and_ten_buckets_keeps_each_level_of_few():
    learned = pipeline.learn_woe(*woe_training(), **WOE_DEFAULT_SETTINGS)

    assert list(learned["contract_type"]["woe"]) == ["monthly", "yearly", "two_year"]
    # Ten distinct tenures, no more than ten buckets: each tenure is a level.
    assert learned["tenure_months"]["levels"]["rule"] == "values"


def test_learn_woe_uses_the_bucket_edges_the_settings_give_for_a_feature():
    settings = WOE_SETTINGS | {"edges": {"tenure_months": OWNER_EDGES}}

    learned = pipeline.learn_woe(*woe_training(), **settings)

    assert learned["tenure_months"]["levels"] == {"rule": "buckets", "edges": [0.0, 3.0, 10.0]}
    assert learned["tenure_months"]["woe"] == pytest.approx(OWNER_EDGES_WOE)
    assert list(learned["tenure_months"]["woe"]) == list(OWNER_EDGES_WOE)
    assert learned["contract_type"]["woe"] == pytest.approx(CONTRACT_WOE)


def test_learn_woe_says_edges_must_be_for_a_numeric_feature():
    settings = WOE_SETTINGS | {"edges": {"contract_type": OWNER_EDGES}}

    message = r"^Setting 'treatment_settings\.woe\.edges' gives edges for 'contract_type', not a numeric feature\.$"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_woe(*woe_training(), **settings)


def test_learn_woe_says_two_levels_of_a_feature_have_the_same_text():
    # The WoE of each level is kept by its text, so 1 and "1" would share one WoE.
    training = pd.DataFrame({"plan": [1, "1", 1, "1", "2"]})
    target = pd.Series([1, 0, 0, 1, 0])

    message = r"^Feature 'plan' has two levels whose text is the same, so the woe step cannot give each its own WoE\.$"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_woe(training, target, n_buckets=10, top_n=10, edges={})


def test_learn_woe_learns_each_levels_woe_when_the_levels_texts_all_differ_whatever_their_types():
    # The number 1 and the texts "2" and "3": three texts, so three levels, each with its own WoE.
    training = pd.DataFrame({"plan": [1, "2", 1, "2", "3"]})
    target = pd.Series([1, 1, 1, 0, 0])

    learned = pipeline.learn_woe(training, target, n_buckets=10, top_n=10, edges={})

    # 3 positive rows and 2 others. 1: 2 positive, 0 others, so half a row each: (2.5 / 3) / (0.5 / 2) = 10 / 3.
    # "2": 1 and 1: (1 / 3) / (1 / 2) = 2 / 3. "3": 0 and 1, so half a row each: (0.5 / 3) / (1.5 / 2) = 2 / 9.
    assert learned["plan"]["woe"] == pytest.approx({"1": np.log(10 / 3), "2": np.log(2 / 3), "3": np.log(2 / 9)})
    assert list(learned["plan"]["woe"]) == ["1", "2", "3"]
    # The IV parts, (positive share - other share) x WoE: 7/12 ln(10/3), -1/6 ln(2/3) and -7/12 ln(2/9).
    iv = 7 / 12 * np.log(10 / 3) - 1 / 6 * np.log(2 / 3) - 7 / 12 * np.log(2 / 9)
    assert learned["plan"]["iv"] == pytest.approx(iv)


def test_learn_woe_returns_values_that_survive_json():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    assert json.loads(json.dumps(learned)) == learned


def test_learn_woe_writes_no_woe_for_an_empty_bucket():
    # Edges 20 and 30 make a bucket above every training tenure, which holds no rows.
    settings = WOE_SETTINGS | {"edges": {"tenure_months": [0, 3, 20, 30]}}

    learned = pipeline.learn_woe(*woe_training(), **settings)

    assert learned["tenure_months"]["woe"]["(20.0, 30.0]"] is None
    assert apply_woe_to(learned, {"contract_type": ["monthly"], "tenure_months": [25]})["tenure_months"].item() == 0


def apply_woe_to(learned: dict, rows: dict) -> pd.DataFrame:
    """The rows given, as a DataFrame, with the learned woe step applied."""
    return pipeline.apply_woe(pd.DataFrame(rows), learned)


def test_apply_woe_replaces_each_feature_of_the_training_rows_with_the_woe_of_its_level():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    treated = apply_woe_to(learned, WOE_TRAINING)

    contract = [CONTRACT_WOE[level] for level in ["monthly"] * 4 + ["yearly"] * 4 + ["(other)"] * 2]
    assert treated["contract_type"].tolist() == pytest.approx(contract)
    tenure = [TENURE_WOE["(0.999, 5.5]" if months <= 5 else "(5.5, 10.0]"] for months in WOE_TRAINING["tenure_months"]]
    assert treated["tenure_months"].tolist() == pytest.approx(tenure)


def test_apply_woe_gives_a_level_the_training_rows_never_had_the_woe_of_other_or_else_0():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    treated = apply_woe_to(learned, WOE_OTHER_ROWS)

    assert treated["contract_type"].tolist() == pytest.approx(OTHER_ROWS_WOE["contract_type"])
    assert treated["tenure_months"].tolist() == pytest.approx(OTHER_ROWS_WOE["tenure_months"])


def test_apply_woe_gives_0_to_a_level_the_training_rows_never_had_when_the_feature_has_no_other():
    # With ten top levels, every contract type of the training rows is a top level, so there is no (other).
    learned = pipeline.learn_woe(*woe_training(), **WOE_DEFAULT_SETTINGS)

    treated = apply_woe_to(learned, WOE_OTHER_ROWS)

    assert treated["contract_type"].tolist() == pytest.approx([0.0, 0.0, CONTRACT_WOE["monthly"]])


def test_apply_woe_works_from_learned_values_read_back_from_json():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)

    read_back = json.loads(json.dumps(learned))

    pd.testing.assert_frame_equal(apply_woe_to(read_back, WOE_OTHER_ROWS), apply_woe_to(learned, WOE_OTHER_ROWS))


def test_apply_woe_leaves_the_rows_given_as_they_were():
    learned = pipeline.learn_woe(*woe_training(), **WOE_SETTINGS)
    rows = pd.DataFrame(WOE_OTHER_ROWS)

    pipeline.apply_woe(rows, learned)

    pd.testing.assert_frame_equal(rows, pd.DataFrame(WOE_OTHER_ROWS))
