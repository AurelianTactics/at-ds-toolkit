"""The register stage's plain parts: the check of the register settings, and the stops before a model is registered."""

from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.register import check_registrable, check_run_finished, run_status

# A whole register settings file's settings.
REGISTER = {"run": "BASE_20261215_150427", "model_name": "CUSTOMER_CHURN", "version_name": "V1"}


# --- the register settings ------------------------------------------------------


def test_check_register_settings_accepts_a_whole_register_settings_file():
    pipeline.check_register_settings(dict(REGISTER))


def test_check_register_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown register setting 'versoin_name'\.$"):
        pipeline.check_register_settings(REGISTER | {"versoin_name": "V1"})


@pytest.mark.parametrize("name", list(REGISTER))
def test_check_register_settings_names_a_missing_setting(name):
    settings = {key: value for key, value in REGISTER.items() if key != name}

    with pytest.raises(ValueError, match=rf"^Missing register setting {name!r}\.$"):
        pipeline.check_register_settings(settings)


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("run", None, r"^Setting 'run' must be the name of a run of the project's Snowflake experiment, not None\.$"),
        ("model_name", "", r"^Setting 'model_name' must be a model name, not ''\.$"),
        ("version_name", 1, r"^Setting 'version_name' must be a version name, not 1\.$"),
    ],
)
def test_check_register_settings_names_a_setting_that_is_not_text(name, value, message):
    with pytest.raises(TypeError, match=message):
        pipeline.check_register_settings(REGISTER | {name: value})


@pytest.mark.parametrize(
    "name, value",
    [("run", "BASE 20261215"), ("model_name", "customer-churn"), ("version_name", "1"), ("version_name", "v1.2")],
)
def test_check_register_settings_says_each_name_is_a_plain_snowflake_name(name, value):
    message = rf"^Setting {name!r} must be a plain Snowflake name: letters, digits and underscores, not starting "
    with pytest.raises(ValueError, match=message):
        pipeline.check_register_settings(REGISTER | {name: value})


def test_the_demo_projects_register_settings_pass_the_check():
    settings = pipeline.read_settings(Path(__file__).parents[2] / "projects" / "customer_churn" / "register.yaml")

    pipeline.check_register_settings(settings)


def test_check_register_settings_accepts_names_in_lower_case():
    pipeline.check_register_settings({"run": "base_20261215_150427", "model_name": "churn", "version_name": "v_2"})


# --- the stops: a run that is not finished ---------------------------------------


def test_a_runs_status_is_found_by_its_name_read_in_upper_case():
    statuses = pd.DataFrame(
        {"run_name": ["BASE_20261215_150427", "BASEX20261215_150427"], "status": ["FAILED", "FINISHED"]}
    )

    assert run_status(statuses, "base_20261215_150427") == "FAILED"
    assert run_status(statuses, "TUNED_20261215_150427") is None
    assert run_status(statuses.iloc[0:0], "BASE_20261215_150427") is None


def test_a_finished_run_can_be_registered():
    check_run_finished("BASE_20261215_150427", "FINISHED", "CUSTOMER_CHURN")


def test_a_failed_run_stops_the_stage_with_one_line():
    with pytest.raises(ValueError, match=r"^The run BASE_20261215_150427 failed, so its model cannot be registered\.$"):
        check_run_finished("BASE_20261215_150427", "FAILED", "CUSTOMER_CHURN")


@pytest.mark.parametrize("status", ["RUNNING", "PAUSED", "CANCELLED"])
def test_a_run_that_is_not_finished_stops_the_stage_with_one_line(status):
    message = rf"^The run BASE_20261215_150427 is not finished: its status is {status}\. Only a finished run's model "
    with pytest.raises(ValueError, match=message):
        check_run_finished("BASE_20261215_150427", status, "CUSTOMER_CHURN")


@pytest.mark.parametrize("algorithm", ["lightgbm", "logistic", "scorecard"])
def test_a_model_fitted_by_lightgbm_logistic_regression_or_the_scorecard_can_be_registered(algorithm):
    check_registrable("BASE_20261215_150427", algorithm)


@pytest.mark.parametrize("algorithm, model", [("woe", "a WoE model"), ("iv", "an IV model")])
def test_a_woe_model_or_an_iv_model_stops_the_stage_with_one_line(algorithm, model):
    message = rf"^The run WOE_20261215_150427 fitted {model}, which cannot be registered in this version\.$"
    with pytest.raises(ValueError, match=message):
        check_registrable("WOE_20261215_150427", algorithm)


def test_a_run_the_snowflake_experiment_does_not_hold_stops_the_stage_with_one_line():
    message = r"^No run BASE_20261215_150427 in the Snowflake experiment CUSTOMER_CHURN\.$"
    with pytest.raises(ValueError, match=message):
        check_run_finished("BASE_20261215_150427", None, "CUSTOMER_CHURN")
