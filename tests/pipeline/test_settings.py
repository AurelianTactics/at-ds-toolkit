"""Experiment settings files are read into a plain dict and checked by one function."""

import copy
import re

import pytest

from at_ds_toolkit import pipeline

from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML


def changed(**settings) -> dict:
    """A deep copy of EXPERIMENT with the settings given replaced."""
    result = copy.deepcopy(EXPERIMENT)
    result.update(settings)
    return result


def without(name: str) -> dict:
    """A deep copy of EXPERIMENT without the setting name."""
    result = copy.deepcopy(EXPERIMENT)
    del result[name]
    return result


def split_changed(**split) -> dict:
    """A deep copy of EXPERIMENT with the split settings given replaced."""
    result = copy.deepcopy(EXPERIMENT)
    result["split"].update(split)
    return result


# --- read_settings -----------------------------------------------------------


def test_read_settings_reads_a_settings_file_into_a_plain_dict(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.read_settings(path) == EXPERIMENT


def test_read_settings_takes_the_path_as_text_too(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(EXPERIMENT_YAML, encoding="utf-8")

    assert pipeline.read_settings(str(path)) == EXPERIMENT


@pytest.mark.parametrize("text", ["", "- table\n- target\n", "just a line\n"])
def test_read_settings_says_a_file_must_hold_a_mapping_of_settings(tmp_path, text):
    path = tmp_path / "base.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(TypeError, match=r"^Settings file .*base\.yaml must hold a mapping of settings\.$"):
        pipeline.read_settings(path)


# --- check_experiment_settings: names ----------------------------------------


def test_check_experiment_settings_accepts_a_whole_experiment():
    pipeline.check_experiment_settings(copy.deepcopy(EXPERIMENT))


def test_check_experiment_settings_accepts_a_split_by_another_column():
    pipeline.check_experiment_settings(split_changed(by="household_id"))


def test_check_experiment_settings_names_an_unknown_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'tabel'\.$"):
        pipeline.check_experiment_settings(changed(tabel="CHURN"))


def test_check_experiment_settings_names_an_unknown_split_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'split\.sed'\.$"):
        pipeline.check_experiment_settings(split_changed(sed=3))


@pytest.mark.parametrize(
    "name",
    ["table", "target", "key", "features", "seed", "split", "algorithm", "treatment", "hyperparameters", "main_metric"],
)
def test_check_experiment_settings_names_a_missing_setting(name):
    with pytest.raises(ValueError, match=rf"^Missing experiment setting '{name}'\.$"):
        pipeline.check_experiment_settings(without(name))


@pytest.mark.parametrize("name", ["method", "seed", "test_rate", "validation_rate"])
def test_check_experiment_settings_names_a_missing_split_setting(name):
    settings = copy.deepcopy(EXPERIMENT)
    del settings["split"][name]

    with pytest.raises(ValueError, match=rf"^Missing experiment setting 'split\.{name}'\.$"):
        pipeline.check_experiment_settings(settings)


def test_check_experiment_settings_says_the_split_is_a_mapping():
    with pytest.raises(TypeError, match=r"^Setting 'split' must be a mapping, not 'random'\.$"):
        pipeline.check_experiment_settings(changed(split="random"))


def test_check_experiment_settings_says_the_hyperparameters_are_a_mapping():
    with pytest.raises(TypeError, match=r"^Setting 'hyperparameters' must be a mapping, not \[1, 2\]\.$"):
        pipeline.check_experiment_settings(changed(hyperparameters=[1, 2]))


# --- check_experiment_settings: values ---------------------------------------


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(algorithm="xgboost"), "Setting 'algorithm' must be one of 'lightgbm', 'woe', 'iv', not 'xgboost'."),
        (changed(main_metric="gini"), "Setting 'main_metric' must be one of 'auc', 'log_loss', not 'gini'."),
        (
            changed(treatment=["categories", "scale"]),
            "Setting 'treatment' must list only 'categories', 'woe', not 'scale'.",
        ),
        (split_changed(method="dates"), "Setting 'split.method' must be one of 'random', not 'dates'."),
        (changed(features=[]), "Setting 'features' must list one or more column names, not none."),
        (split_changed(test_rate=0), "Setting 'split.test_rate' must be above 0 and below 1, not 0."),
        (split_changed(test_rate=1), "Setting 'split.test_rate' must be above 0 and below 1, not 1."),
        (split_changed(validation_rate=1.5), "Setting 'split.validation_rate' must be above 0 and below 1, not 1.5."),
        (
            changed(hyperparameters={"n_estimators": 20, "random_state": 3}),
            "Hyperparameter 'random_state' must not be given: the seed comes from the setting 'seed'.",
        ),
        (
            changed(hyperparameters={"seed": 3}),
            "Hyperparameter 'seed' must not be given: the seed comes from the setting 'seed'.",
        ),
    ],
)
def test_check_experiment_settings_names_a_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(treatment="categories"), "Setting 'treatment' must be a list, not 'categories'."),
        (changed(features="tenure_months"), "Setting 'features' must be a list of column names, not 'tenure_months'."),
        (changed(features=["tenure_months", 3]), "Setting 'features' must be a list of column names, not ['tenure_mon"),
        (changed(seed="7"), "Setting 'seed' must be a whole number, not '7'."),
        (changed(seed=True), "Setting 'seed' must be a whole number, not True."),
        (split_changed(seed=1.5), "Setting 'split.seed' must be a whole number, not 1.5."),
        (split_changed(validation_rate="0.2"), "Setting 'split.validation_rate' must be a number, not '0.2'."),
    ],
)
def test_check_experiment_settings_names_a_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message)):
        pipeline.check_experiment_settings(settings)


def test_check_experiment_settings_accepts_no_treatment_steps():
    pipeline.check_experiment_settings(changed(treatment=[]))


# --- check_experiment_settings: early stopping and monotonic directions ------


def test_check_experiment_settings_accepts_early_stopping_rounds_and_monotonic_directions():
    pipeline.check_experiment_settings(changed(early_stopping_rounds=50, monotonic={"tenure_months": -1}))


def test_check_experiment_settings_names_a_feature_of_monotonic_that_is_not_a_listed_feature():
    with pytest.raises(ValueError, match=r"^Feature 'income' of the setting 'monotonic' is not a listed feature\.$"):
        pipeline.check_experiment_settings(changed(monotonic={"tenure_months": 1, "income": 1}))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(monotonic={"tenure_months": 0}), "Setting 'monotonic.tenure_months' must be 1 or -1, not 0."),
        (changed(monotonic={"tenure_months": 2}), "Setting 'monotonic.tenure_months' must be 1 or -1, not 2."),
        (changed(monotonic={"tenure_months": True}), "Setting 'monotonic.tenure_months' must be 1 or -1, not True."),
        (changed(early_stopping_rounds=0), "Setting 'early_stopping_rounds' must be 1 or more, not 0."),
    ],
)
def test_check_experiment_settings_names_a_direction_or_a_number_of_rounds_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(monotonic=["tenure_months"]), "Setting 'monotonic' must be a mapping, not ['tenure_months']."),
        (changed(early_stopping_rounds=10.0), "Setting 'early_stopping_rounds' must be a whole number, not 10.0."),
    ],
)
def test_check_experiment_settings_names_a_monotonic_or_rounds_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


# --- check_experiment_settings: the woe step and the WoE and IV models -------


# The start of the line that says bucket edges given for tenure_months are not allowed.
EDGES_RULE = "Setting 'treatment_settings.woe.edges' must give 'tenure_months' two or more edges, each above the one before, not "


def woe_changed(**woe) -> dict:
    """A deep copy of EXPERIMENT with the woe step's settings given under treatment_settings."""
    return changed(treatment=["woe"], treatment_settings={"woe": woe})


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_check_experiment_settings_accepts_the_woe_and_iv_models_after_the_woe_step(algorithm):
    pipeline.check_experiment_settings(changed(algorithm=algorithm, treatment=["categories", "woe"]))


def test_check_experiment_settings_accepts_the_woe_steps_own_settings():
    pipeline.check_experiment_settings(woe_changed(n_buckets=5, top_n=3, edges={"tenure_months": [0, 12, 24.5]}))


def test_check_experiment_settings_accepts_empty_treatment_settings():
    pipeline.check_experiment_settings(changed(treatment_settings={}))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            changed(algorithm="woe", treatment=["categories"]),
            "Algorithm 'woe' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="iv", treatment=["woe", "categories"]),
            "Algorithm 'iv' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (
            changed(algorithm="woe", treatment=[]),
            "Algorithm 'woe' needs the woe treatment step, as the last step of the setting 'treatment'.",
        ),
        (changed(treatment_settings={"scale": {}}), "Unknown experiment setting 'treatment_settings.scale'."),
        (woe_changed(buckets=5), "Unknown experiment setting 'treatment_settings.woe.buckets'."),
        (woe_changed(n_buckets=0), "Setting 'treatment_settings.woe.n_buckets' must be 1 or more, not 0."),
        (woe_changed(top_n=-1), "Setting 'treatment_settings.woe.top_n' must be 1 or more, not -1."),
        (woe_changed(edges={"tenure_months": [0]}), EDGES_RULE + "[0]."),
        (woe_changed(edges={"tenure_months": [0, 12, 12]}), EDGES_RULE + "[0, 12, 12]."),
    ],
)
def test_check_experiment_settings_names_a_woe_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(treatment_settings=["woe"]), "Setting 'treatment_settings' must be a mapping, not ['woe']."),
        (changed(treatment_settings={"woe": 5}), "Setting 'treatment_settings.woe' must be a mapping, not 5."),
        (woe_changed(n_buckets=2.5), "Setting 'treatment_settings.woe.n_buckets' must be a whole number, not 2.5."),
        (woe_changed(edges=[0, 12]), "Setting 'treatment_settings.woe.edges' must be a mapping, not [0, 12]."),
        (
            woe_changed(edges={"tenure_months": 12}),
            "Setting 'treatment_settings.woe.edges' must give 'tenure_months' a list of numbers, not 12.",
        ),
        (
            woe_changed(edges={"tenure_months": [0, "12"]}),
            "Setting 'treatment_settings.woe.edges' must give 'tenure_months' a list of numbers, not [0, '12'].",
        ),
    ],
)
def test_check_experiment_settings_names_a_woe_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)
