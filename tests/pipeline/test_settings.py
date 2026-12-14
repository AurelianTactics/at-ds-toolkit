"""Experiment settings files are read into a plain dict and checked by one function."""

import copy
import re

import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import settings as settings_module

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
        (changed(algorithm="xgboost"), "Setting 'algorithm' must be one of 'lightgbm', not 'xgboost'."),
        (changed(main_metric="gini"), "Setting 'main_metric' must be one of 'auc', 'log_loss', not 'gini'."),
        (changed(treatment=["categories", "scale"]), "Setting 'treatment' must list only 'categories', not 'scale'."),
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


# --- check_experiment_settings: tuning ---------------------------------------

# A tune section that tunes one integer and one number hyperparameter.
TUNE = {
    "metric": "auc",
    "trials": 30,
    "search": "random",
    "ranges": {"num_leaves": [15, 255], "learning_rate": [0.01, 0.2]},
}


def tune_changed(**tune) -> dict:
    """A deep copy of EXPERIMENT with the tune section TUNE, with the tune settings given replaced."""
    return changed(tune=copy.deepcopy(TUNE) | tune)


def test_check_experiment_settings_accepts_a_tune_section():
    pipeline.check_experiment_settings(tune_changed())


def test_check_experiment_settings_accepts_a_bayesian_search_and_a_range_whose_low_is_its_high():
    pipeline.check_experiment_settings(tune_changed(search="bayes", ranges={"num_leaves": [31, 31]}))


def test_check_experiment_settings_names_an_unknown_or_a_missing_tune_setting():
    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'tune\.metirc'\.$"):
        pipeline.check_experiment_settings(tune_changed(metirc="auc"))
    tune = copy.deepcopy(TUNE)
    del tune["trials"]
    with pytest.raises(ValueError, match=r"^Missing experiment setting 'tune\.trials'\.$"):
        pipeline.check_experiment_settings(changed(tune=tune))


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_check_experiment_settings_says_an_algorithm_with_nothing_to_tune_takes_no_tune_section(algorithm, monkeypatch):
    # The WoE model and the IV model may not be known algorithms yet, so the check is made to know them.
    monkeypatch.setattr(settings_module, "ALGORITHMS", [*settings_module.ALGORITHMS, "woe", "iv"])
    monkeypatch.setattr(settings_module, "TREATMENT_STEPS", [*settings_module.TREATMENT_STEPS, "woe"])
    settings = tune_changed() | {"algorithm": algorithm, "treatment": ["woe"]}

    message = f"Algorithm {algorithm!r} has nothing to tune: leave out the setting 'tune'."
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (tune_changed(metric="gini"), "Setting 'tune.metric' must be one of 'auc', 'log_loss', not 'gini'."),
        (tune_changed(search="grid"), "Setting 'tune.search' must be one of 'random', 'bayes', not 'grid'."),
        (tune_changed(trials=0), "Setting 'tune.trials' must be 1 or more, not 0."),
        (tune_changed(ranges={}), "Setting 'tune.ranges' must give a range for one or more hyperparameters, not none."),
        (
            tune_changed(ranges={"num_leaves": [255, 15]}),
            "Setting 'tune.ranges.num_leaves' must have its low no higher than its high, not [255, 15].",
        ),
        (
            tune_changed(ranges={"random_state": [1, 9]}),
            "Hyperparameter 'random_state' must not be tuned: the seed comes from the setting 'seed'.",
        ),
    ],
)
def test_check_experiment_settings_names_a_tune_value_it_does_not_allow(settings, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (changed(tune=["auc", 30]), "Setting 'tune' must be a mapping, not ['auc', 30]."),
        (tune_changed(trials=30.0), "Setting 'tune.trials' must be a whole number, not 30.0."),
        (tune_changed(ranges=[15, 255]), "Setting 'tune.ranges' must be a mapping, not [15, 255]."),
        (
            tune_changed(ranges={"num_leaves": [15, 63, 255]}),
            "Setting 'tune.ranges.num_leaves' must be a low and a high, two numbers, not [15, 63, 255].",
        ),
        (
            tune_changed(ranges={"num_leaves": 31}),
            "Setting 'tune.ranges.num_leaves' must be a low and a high, two numbers, not 31.",
        ),
        (
            tune_changed(ranges={"learning_rate": ["0.01", 0.2]}),
            "Setting 'tune.ranges.learning_rate' must be a low and a high, two numbers, not ['0.01', 0.2].",
        ),
        (
            tune_changed(ranges={"extra_trees": [False, True]}),
            "Setting 'tune.ranges.extra_trees' must be a low and a high, two numbers, not [False, True].",
        ),
    ],
)
def test_check_experiment_settings_names_a_tune_value_of_the_wrong_type(settings, message):
    with pytest.raises(TypeError, match="^" + re.escape(message) + "$"):
        pipeline.check_experiment_settings(settings)
