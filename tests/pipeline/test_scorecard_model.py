"""The scorecard writes a logistic regression on WoE as points for each level of each feature, adding up to its score."""

import math

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import logistic_model, scorecard_model

from data.pipeline_scorecard import COEFFICIENTS, POINTS, SCALING, TRAINING_LEVELS, WOE_LEARNED
from data.pipeline_woe import TARGET, TRAINING, WOE_SETTINGS


def test_the_points_table_gives_each_level_of_each_feature_its_points_by_hand():
    points = scorecard_model.points(pd.DataFrame(COEFFICIENTS), WOE_LEARNED, SCALING)

    pd.testing.assert_frame_equal(points, pd.DataFrame(POINTS), atol=1e-6)


def fitted_scorecard(scaling: dict) -> tuple[pd.Series, pd.Series]:
    """Fit the scorecard on the hand-built training rows after the woe step, and return, for each row, the sum of the
    points of its levels and the odds of the other class against the positive class that the scorecard gives it.
    """
    training, target = pd.DataFrame(TRAINING), pd.Series(TARGET, name="churned")
    learned = pipeline.learn_woe(training, target, **WOE_SETTINGS)
    x = pipeline.apply_woe(training, learned)
    model = scorecard_model.fit(x, target, {}, seed=0)
    table = scorecard_model.points(logistic_model.coefficients(model), learned, scaling)
    points = table.set_index(["feature", "level"])["points"]
    row_points = sum(pd.Series([points[(name, level)] for level in levels]) for name, levels in TRAINING_LEVELS.items())
    chance = pd.Series(scorecard_model.predict(model, x))
    return row_points, (1 - chance) / chance


def test_the_points_of_a_rows_levels_add_up_to_the_logistic_regressions_score_scaled_by_the_three_settings():
    row_points, odds = fitted_scorecard(SCALING)

    # The score scales the log odds of the other class: 500 at odds of 1, and 20 more each time the odds double.
    factor = 20 / math.log(2)
    assert row_points.tolist() == pytest.approx((500 + factor * odds.apply(math.log)).tolist())


def test_the_points_of_a_row_with_missing_values_add_up_to_its_score():
    training, target = pd.DataFrame(TRAINING), pd.Series(TARGET, name="churned")
    learned = pipeline.learn_woe(training, target, **WOE_SETTINGS)
    model = scorecard_model.fit(pipeline.apply_woe(training, learned), target, {}, seed=0)
    table = scorecard_model.points(logistic_model.coefficients(model), learned, SCALING)
    # The training rows had no missing value, so both features' missing values are levels they never had.
    row = pd.DataFrame({"contract_type": [None], "tenure_months": [None]}).astype({"tenure_months": "float64"})

    chance = scorecard_model.predict(model, pipeline.apply_woe(row, learned))[0]

    points = table.set_index(["feature", "level"])["points"]
    row_points = points[("contract_type", "(missing)")] + points[("tenure_months", "(missing)")]
    factor = 20 / math.log(2)
    assert row_points == pytest.approx(500 + factor * math.log((1 - chance) / chance))


def test_a_row_at_the_base_odds_gets_the_base_points():
    _, odds = fitted_scorecard(SCALING)
    scaling = {"base_points": 600, "base_odds": odds[0], "points_to_double_odds": 20}

    row_points, _ = fitted_scorecard(scaling)

    assert row_points[0] == pytest.approx(600)


def test_doubling_a_rows_odds_adds_the_points_to_double_the_odds():
    _, odds = fitted_scorecard(SCALING)
    # Base odds of half row 0's odds, so row 0's odds are twice the base odds.
    scaling = {"base_points": 600, "base_odds": odds[0] / 2, "points_to_double_odds": 20}

    row_points, _ = fitted_scorecard(scaling)

    assert row_points[0] == pytest.approx(620)


def test_more_points_mean_the_positive_class_is_less_likely():
    row_points, odds = fitted_scorecard(SCALING)

    chance = 1 / (1 + odds)
    assert row_points.rank().tolist() == (-chance).rank().tolist()
