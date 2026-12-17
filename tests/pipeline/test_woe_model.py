"""The WoE model and the IV model score a row as the log odds of the baseline plus the sum of its WoE, worked by hand."""

import json
import math

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import iv_model, woe_model

from data.pipeline_woe import (
    CONTRACT_IV,
    CONTRACT_WOE,
    IV_MODEL_SCORE,
    TARGET,
    TENURE_IV,
    TRAINING,
    WOE_DEFAULT_SETTINGS,
    WOE_MODEL_SCORE,
    WOE_SETTINGS,
)


def fitted(model_module) -> tuple[dict, pd.DataFrame]:
    """The model of model_module fitted on the hand-built training rows after the woe step, and those treated rows."""
    training, target = pd.DataFrame(TRAINING), pd.Series(TARGET, name="churned")
    learned = pipeline.learn_woe(training, target, **WOE_SETTINGS)
    x = pipeline.apply_woe(training, learned)
    return model_module.fit(x, target, learned), x


# --- the WoE model -----------------------------------------------------------


def test_the_woe_model_scores_a_row_as_the_baseline_log_odds_plus_its_woe_by_hand():
    model, x = fitted(woe_model)

    assert woe_model.predict(model, x)[0] == pytest.approx(WOE_MODEL_SCORE)


def test_the_woe_model_holds_the_baseline_and_each_features_woe_table_with_a_weight_of_1():
    model, _ = fitted(woe_model)

    assert model["baseline"] == 0.4
    assert model["log_odds"] == pytest.approx(math.log(2 / 3))
    assert list(model["features"]) == ["contract_type", "tenure_months"]
    assert model["features"]["contract_type"]["weight"] == 1.0
    assert model["features"]["contract_type"]["woe"] == pytest.approx(CONTRACT_WOE)
    assert model["features"]["tenure_months"]["weight"] == 1.0


def test_the_woe_model_is_a_readable_table_that_survives_json():
    model, _ = fitted(woe_model)

    assert json.loads(json.dumps(model)) == model


def test_the_woe_model_scores_every_row_as_a_chance_of_the_positive_class():
    model, x = fitted(woe_model)

    predictions = woe_model.predict(model, x)

    assert len(predictions) == 10
    assert ((predictions > 0) & (predictions < 1)).all()


# --- the IV model ------------------------------------------------------------


def test_the_iv_model_scores_a_row_with_each_woe_weighted_by_its_features_share_of_the_iv_by_hand():
    model, x = fitted(iv_model)

    assert iv_model.predict(model, x)[0] == pytest.approx(IV_MODEL_SCORE, abs=1e-6)


def test_the_iv_model_holds_each_features_share_of_the_total_iv_as_its_weight():
    model, _ = fitted(iv_model)

    total = CONTRACT_IV + TENURE_IV
    assert model["features"]["contract_type"]["weight"] == pytest.approx(CONTRACT_IV / total, abs=1e-6)
    assert model["features"]["tenure_months"]["weight"] == pytest.approx(TENURE_IV / total, abs=1e-6)
    assert model["features"]["contract_type"]["iv"] == pytest.approx(CONTRACT_IV, abs=1e-6)
    assert json.loads(json.dumps(model)) == model


def test_the_iv_model_weighs_every_feature_0_when_no_feature_has_any_iv():
    # Both classes spread the same over each level, so every WoE and every IV is 0.
    training = pd.DataFrame({"plan": ["a", "a", "b", "b"]})
    target = pd.Series([1, 0, 1, 0])
    learned = pipeline.learn_woe(training, target, **WOE_DEFAULT_SETTINGS)

    model = iv_model.fit(pipeline.apply_woe(training, learned), target, learned)

    assert model["features"]["plan"]["weight"] == 0.0
    assert iv_model.predict(model, training.assign(plan=0.0)).tolist() == [0.5] * 4
