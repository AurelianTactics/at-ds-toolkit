"""Each treatment step learns its values from the training rows and applies them to any rows: categories and woe."""

import json

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.eda import pandas_eda

from data.pipeline_treatment import CATEGORIES, OTHER_ROWS, TRAINING
from data.pipeline_woe import (
    CONTRACT_IV,
    CONTRACT_WOE,
    OTHER_ROWS_WOE,
    OWNER_EDGES,
    OWNER_EDGES_WOE,
    TENURE_EDGES,
    TENURE_IV,
    TENURE_WOE,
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


def test_apply_categories_makes_each_learned_feature_a_category_of_the_learned_levels():
    treated = pipeline.apply_categories(pd.DataFrame(TRAINING), CATEGORIES)

    for name, levels in CATEGORIES.items():
        assert treated[name].cat.categories.tolist() == levels
    assert treated["contract_type"].tolist()[:6] == TRAINING["contract_type"][:6]
    assert pd.isna(treated["contract_type"].iloc[6])


def test_apply_categories_makes_a_level_the_training_rows_never_had_missing():
    treated = pipeline.apply_categories(pd.DataFrame(OTHER_ROWS), CATEGORIES)

    assert treated["contract_type"].tolist() == ["yearly", np.nan, np.nan]
    assert treated["plan"].tolist() == [np.nan, "a", "c"]
    assert treated["plan"].cat.categories.tolist() == ["c", "a", "b"]


def test_apply_categories_leaves_the_numeric_features_and_the_rows_given_as_they_were():
    rows = pd.DataFrame(OTHER_ROWS)

    treated = pipeline.apply_categories(rows, CATEGORIES)

    assert treated["tenure_months"].tolist() == [9, 10, 11]
    pd.testing.assert_frame_equal(rows, pd.DataFrame(OTHER_ROWS))


# --- woe ---------------------------------------------------------------------


def woe_training() -> tuple[pd.DataFrame, pd.Series]:
    """The woe step's hand-built training rows, and their target."""
    return pd.DataFrame(WOE_TRAINING), pd.Series(WOE_TARGET, name="churned")


def test_learn_woe_learns_each_features_woe_at_each_level_and_its_iv():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    assert list(learned) == ["contract_type", "tenure_months"]
    assert learned["contract_type"]["woe"] == pytest.approx(CONTRACT_WOE)
    assert list(learned["contract_type"]["woe"]) == list(CONTRACT_WOE)
    assert learned["contract_type"]["iv"] == pytest.approx(CONTRACT_IV, abs=1e-6)
    assert learned["tenure_months"]["woe"] == pytest.approx(TENURE_WOE)
    assert list(learned["tenure_months"]["woe"]) == list(TENURE_WOE)
    assert learned["tenure_months"]["iv"] == pytest.approx(TENURE_IV, abs=1e-6)


def test_learn_woe_learns_the_woe_that_woe_table_shows_on_the_training_rows():
    training, target = woe_training()

    learned = pipeline.learn_woe(training, target, WOE_SETTINGS)

    table = pandas_eda.woe_table(training.assign(churned=target), "churned", top_n=2, n_buckets=2)
    for name in ["contract_type", "tenure_months"]:
        assert learned[name]["woe"] == table.loc[name, "woe"].to_dict()
        assert learned[name]["iv"] == table.loc[name, "iv_part"].sum()


def test_learn_woe_learns_the_levels_by_the_level_rules():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    assert learned["contract_type"]["levels"] == {"kind": "categorical", "top": ["monthly", "yearly"]}
    assert learned["tenure_months"]["levels"] == {"kind": "buckets", "edges": TENURE_EDGES}


def test_learn_woe_takes_ten_top_levels_and_ten_buckets_when_its_settings_give_none():
    learned = pipeline.learn_woe(*woe_training(), {})

    assert list(learned["contract_type"]["woe"]) == ["monthly", "yearly", "two_year"]
    # Ten distinct tenures, no more than ten buckets: each tenure is a level.
    assert learned["tenure_months"]["levels"]["kind"] == "values"


def test_learn_woe_uses_the_bucket_edges_the_settings_give_for_a_feature():
    settings = WOE_SETTINGS | {"edges": {"tenure_months": OWNER_EDGES}}

    learned = pipeline.learn_woe(*woe_training(), settings)

    assert learned["tenure_months"]["levels"] == {"kind": "buckets", "edges": [0.0, 3.0, 10.0]}
    assert learned["tenure_months"]["woe"] == pytest.approx(OWNER_EDGES_WOE)
    assert list(learned["tenure_months"]["woe"]) == list(OWNER_EDGES_WOE)
    assert learned["contract_type"]["woe"] == pytest.approx(CONTRACT_WOE)


def test_learn_woe_says_edges_must_be_for_a_numeric_feature():
    settings = WOE_SETTINGS | {"edges": {"contract_type": OWNER_EDGES}}

    message = r"^Setting 'treatment_settings\.woe\.edges' gives edges for 'contract_type', not a numeric feature\.$"
    with pytest.raises(ValueError, match=message):
        pipeline.learn_woe(*woe_training(), settings)


def test_learn_woe_returns_values_that_survive_json():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    assert json.loads(json.dumps(learned)) == learned


def test_learn_woe_writes_no_woe_for_an_empty_bucket():
    # Edges 20 and 30 make a bucket above every training tenure, which holds no rows.
    settings = WOE_SETTINGS | {"edges": {"tenure_months": [0, 3, 20, 30]}}

    learned = pipeline.learn_woe(*woe_training(), settings)

    assert learned["tenure_months"]["woe"]["(20.0, 30.0]"] is None
    assert apply_woe_to(learned, {"contract_type": ["monthly"], "tenure_months": [25]})["tenure_months"].item() == 0


def apply_woe_to(learned: dict, rows: dict) -> pd.DataFrame:
    """The rows given, as a DataFrame, with the learned woe step applied."""
    return pipeline.apply_woe(pd.DataFrame(rows), learned)


def test_apply_woe_replaces_each_feature_of_the_training_rows_with_the_woe_of_its_level():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    treated = apply_woe_to(learned, WOE_TRAINING)

    contract = [CONTRACT_WOE[level] for level in ["monthly"] * 4 + ["yearly"] * 4 + ["(other)"] * 2]
    assert treated["contract_type"].tolist() == pytest.approx(contract)
    tenure = [TENURE_WOE["(0.999, 5.5]" if months <= 5 else "(5.5, 10.0]"] for months in WOE_TRAINING["tenure_months"]]
    assert treated["tenure_months"].tolist() == pytest.approx(tenure)


def test_apply_woe_gives_a_level_the_training_rows_never_had_the_woe_of_other_or_else_0():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    treated = apply_woe_to(learned, WOE_OTHER_ROWS)

    assert treated["contract_type"].tolist() == pytest.approx(OTHER_ROWS_WOE["contract_type"])
    assert treated["tenure_months"].tolist() == pytest.approx(OTHER_ROWS_WOE["tenure_months"])


def test_apply_woe_gives_0_to_a_level_the_training_rows_never_had_when_the_feature_has_no_other():
    # With ten top levels, every contract type of the training rows is a top level, so there is no (other).
    learned = pipeline.learn_woe(*woe_training(), {})

    treated = apply_woe_to(learned, WOE_OTHER_ROWS)

    assert treated["contract_type"].tolist() == pytest.approx([0.0, 0.0, CONTRACT_WOE["monthly"]])


def test_apply_woe_works_from_learned_values_read_back_from_json():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)

    read_back = json.loads(json.dumps(learned))

    pd.testing.assert_frame_equal(apply_woe_to(read_back, WOE_OTHER_ROWS), apply_woe_to(learned, WOE_OTHER_ROWS))


def test_apply_woe_leaves_the_rows_given_as_they_were():
    learned = pipeline.learn_woe(*woe_training(), WOE_SETTINGS)
    rows = pd.DataFrame(WOE_OTHER_ROWS)

    pipeline.apply_woe(rows, learned)

    pd.testing.assert_frame_equal(rows, pd.DataFrame(WOE_OTHER_ROWS))
