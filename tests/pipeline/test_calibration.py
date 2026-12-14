"""Calibration is fitted on the predictions of the validation rows, and applied to any predictions, worked by hand."""

import json

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_calibration import (
    ISOTONIC_NEW,
    ISOTONIC_PREDICTIONS,
    ISOTONIC_STEPS,
    ISOTONIC_TARGET,
    SIGMOID_INTERCEPT,
    SIGMOID_NEW,
    SIGMOID_PREDICTIONS,
    SIGMOID_SLOPE,
    SIGMOID_TARGET,
)


def test_fit_calibration_by_sigmoid_fits_a_slope_and_an_intercept_on_the_log_odds_worked_out_by_hand():
    calibration = pipeline.fit_calibration(pd.Series(SIGMOID_PREDICTIONS), pd.Series(SIGMOID_TARGET), "sigmoid")

    assert calibration == {
        "method": "sigmoid",
        "slope": pytest.approx(SIGMOID_SLOPE),
        "intercept": pytest.approx(SIGMOID_INTERCEPT),
    }


def test_apply_calibration_by_sigmoid_gives_the_chances_worked_out_by_hand():
    calibration = pipeline.fit_calibration(pd.Series(SIGMOID_PREDICTIONS), pd.Series(SIGMOID_TARGET), "sigmoid")

    calibrated = pipeline.apply_calibration(pd.Series(list(SIGMOID_NEW)), calibration)

    assert calibrated.tolist() == pytest.approx(list(SIGMOID_NEW.values()))


def test_fit_calibration_by_isotonic_pools_the_target_rates_that_fall_into_steps_worked_out_by_hand():
    calibration = pipeline.fit_calibration(pd.Series(ISOTONIC_PREDICTIONS), pd.Series(ISOTONIC_TARGET), "isotonic")

    assert calibration == {"method": "isotonic"} | ISOTONIC_STEPS


def test_apply_calibration_by_isotonic_reads_between_the_steps_and_holds_the_end_steps_beyond_them():
    calibration = pipeline.fit_calibration(pd.Series(ISOTONIC_PREDICTIONS), pd.Series(ISOTONIC_TARGET), "isotonic")

    calibrated = pipeline.apply_calibration(pd.Series(list(ISOTONIC_NEW)), calibration)

    assert calibrated.tolist() == pytest.approx(list(ISOTONIC_NEW.values()))


@pytest.mark.parametrize(
    ("predictions", "target", "method"),
    [(SIGMOID_PREDICTIONS, SIGMOID_TARGET, "sigmoid"), (ISOTONIC_PREDICTIONS, ISOTONIC_TARGET, "isotonic")],
)
def test_a_calibration_is_a_plain_dict_that_reads_back_from_json_and_scores_the_same(predictions, target, method):
    calibration = pipeline.fit_calibration(pd.Series(predictions), pd.Series(target), method)

    read_back = json.loads(json.dumps(calibration))

    assert read_back == calibration
    new = pd.Series([0.05, 0.25, 0.5, 0.95])
    assert pipeline.apply_calibration(new, read_back).tolist() == pipeline.apply_calibration(new, calibration).tolist()


def test_apply_calibration_by_sigmoid_gives_a_chance_to_predictions_of_0_and_1():
    calibration = {"method": "sigmoid", "slope": 1.0, "intercept": 0.0}

    calibrated = pipeline.apply_calibration(pd.Series([0.0, 1.0]), calibration)

    assert calibrated[0] == pytest.approx(0.0) and calibrated[0] > 0
    assert calibrated[1] == pytest.approx(1.0) and calibrated[1] < 1


def test_fit_calibration_says_a_method_it_does_not_know():
    with pytest.raises(ValueError, match="Calibration method 'beta' must be 'sigmoid' or 'isotonic'."):
        pipeline.fit_calibration(pd.Series(SIGMOID_PREDICTIONS), pd.Series(SIGMOID_TARGET), "beta")
